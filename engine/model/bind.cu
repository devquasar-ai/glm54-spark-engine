// Binding the weights (model.h): a rank's .glw file (engine/weights/glm54.py), or synthetic weights in the same
// formats and layouts (benches). Every layer has the same formats: q_a, kv_a, q_b, W_UV, o_proj, the MLPs and the
// experts NVFP4 tiles; W_UK^T (dequantised), the indexer, the router, the norms, eh_proj and the head BF16. A tensor
// in another format is refused, never reinterpreted.
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "experts/layout.h"
#include "model/impl.h"

namespace glm::model {

using namespace detail;
using ::glm::WFmt;

namespace {

__device__ __forceinline__ uint64_t mix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
__device__ __forceinline__ float unit(uint64_t v) { return (float)(v >> 40) * (1.f / 16777216.f); }
__device__ __forceinline__ uint64_t hsh(uint64_t seed, size_t i) { return mix64(seed ^ (i * 0x632BE59BD9B4E019ull)); }
__device__ __forceinline__ uint16_t bf16_of(float v) { return __bfloat16_as_ushort(__float2bfloat16_rn(v)); }

// e4m3 codes of magnitude 0.25 .. 3.75 (exponents 5..8), either sign (fill_cache's FP8 index keys)
__global__ void k_fill_fp8(uint8_t* p, size_t n, uint64_t seed) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const uint64_t v = hsh(seed, i);
    p[i] = (uint8_t)((v & 0x80) | ((5 + (v >> 8) % 4) << 3) | ((v >> 16) & 7));
  }
}
__global__ void k_fill_f32(float* p, size_t n, uint64_t seed, float center, float half) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = center + half * (2.f * unit(hsh(seed, i)) - 1.f);
}
// uniform in center +- half; with two regions [0, n1) and [n1, n) of their own half widths (an expert's gate+up, down)
__global__ void k_fill_bf16(uint16_t* p, size_t n, uint64_t seed, float center, float half, size_t per = 0,
                            size_t n1 = 0, float half2 = 0.f) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const float h = per && i % per >= n1 ? half2 : half;
    p[i] = bf16_of(center + h * (2.f * unit(hsh(seed, i)) - 1.f));
  }
}
// NVFP4 tiles (2,304-byte blocks): uniform nibbles, e4m3 scales 1 .. 1.875 (as bytes; every matrix is whole blocks)
__global__ void k_fill_q4(uint32_t* p, size_t n, uint64_t seed) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const uint32_t v = (uint32_t)(hsh(seed, i) >> 13);
    p[i] = i % (gx::kQ4Blk / 4) < 512 ? v : 0x38383838u + (v & 0x07070707u);
  }
}
// RoPE table [P][32]: angle p * inv_freq[i] in f32, cos and sin rounded to bf16 (not torch's table bit for bit)
__global__ void k_rope(uint32_t* t, int P) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)P * 32) return;
  const int p = (int)(i / 32), j = (int)(i % 32);
  const float inv = 1.f / powf(8000000.f, (float)(2 * j) / 64.f);
  const float ang = (float)p * inv;
  const uint32_t c = bf16_of(cosf(ang));
  const uint32_t s = bf16_of(sinf(ang));
  t[i] = c | s << 16;
}

int grid_of(size_t n) { return (int)std::min<size_t>((n + 255) / 256, 4096); }

constexpr float kQ4Rms = 4.27f;  // rms of such an element before weight_scale_2: 2.93 x 1.46

}  // namespace

struct detail::Synth {
  std::vector<void*> ptrs;
  uint64_t seed = 1, k = 0;
  size_t bytes = 0;
  bool bf16t = true;
  ~Synth() {
    for (void* p : ptrs) cudaFree(p);
  }
  template <class T>
  T* alloc(size_t n) {
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(T) + 256));
    ptrs.push_back(p);
    bytes += n * sizeof(T);
    return static_cast<T*>(p);
  }
  uint64_t next() { return seed * 0x9E3779B97F4A7C15ull + (++k) * 0xD1B54A32D192ED03ull; }
  uint16_t* bf16(size_t n, float center, float half) {
    uint16_t* p = alloc<uint16_t>(n);
    k_fill_bf16<<<grid_of(n), 256>>>(p, n, next(), center, half);
    return p;
  }
  float* f32(size_t n, float center, float half) {
    float* p = alloc<float>(n);
    k_fill_f32<<<grid_of(n), 256>>>(p, n, next(), center, half);
    return p;
  }
  // a projection [N][K] with outputs of rms ~ gain x the input's: BF16 (kBF16T unless row-major is asked) or NVFP4
  Proj proj(WFmt f, int N, int K, float gain = 1.f) {
    Proj w;
    w.fmt = f == WFmt::kBF16 && bf16t ? WFmt::kBF16T : f, w.n = N, w.k = K;
    const float rms = gain / std::sqrt((float)K);
    if (f == WFmt::kNVFP4) {
      const size_t words = ::glm::weight_bytes(f, N, K) / 4;
      uint32_t* p = alloc<uint32_t>(words);
      k_fill_q4<<<grid_of(words), 256>>>(p, words, next());
      w.w = p, w.s2[0] = w.s2[1] = rms / kQ4Rms;
    } else {
      w.w = bf16((size_t)N * K, 0.f, std::sqrt(3.f) * rms);
    }
    return w;
  }
};

void detail::SynthFree::operator()(Synth* s) const { delete s; }

// Synthetic NVFP4 routed-expert pools of all 256 experts: gate/up of rms 1/sqrt(6144), down 0.5/sqrt(512).
Model::Impl::SynthPools Model::Impl::synth_pools(const SynthOptions& so) {
  if (!synth) synth.reset(new Synth()), synth->seed = so.seed;
  Synth& S = *synth;
  const size_t gu = gx::mat_bytes(gx::kNVFP4, gx::kI, gx::kH), per = 2 * gu + gx::mat_bytes(gx::kNVFP4, gx::kH, gx::kI);
  const float rgu = 1.f / std::sqrt((float)gx::kH), rdn = 0.5f / std::sqrt((float)gx::kI);
  SynthPools P;
  P.exp_bytes = (double)per;
  for (int i = 0; i < std::max(1, so.expert_pools); ++i) {
    const size_t words = per * gx::kE / 4;
    uint32_t* p = S.alloc<uint32_t>(words);
    k_fill_q4<<<grid_of(words), 256>>>(p, words, S.next());
    std::vector<gx::MatDesc> d((size_t)gx::kE * 3);
    for (int e = 0; e < gx::kE; ++e)
      for (int j = 0; j < 3; ++j) d[e * 3 + j] = gx::make_desc(per * e + gu * j, (j < 2 ? rgu : rdn) / kQ4Rms, gx::kNVFP4);
    gx::MatDesc* dd = S.alloc<gx::MatDesc>(d.size());
    CUDA_CHECK(cudaMemcpy(dd, d.data(), d.size() * sizeof(gx::MatDesc), cudaMemcpyHostToDevice));
    P.pool.push_back(reinterpret_cast<const uint8_t*>(p)), P.desc.push_back(dd);
  }
  return P;
}

void Model::Impl::bind_synth(const SynthOptions& so) {
  using namespace ::glm;
  if (!synth) synth.reset(new Synth());
  Synth& S = *synth;
  S.seed = so.seed;
  S.bf16t = !so.bf16_rowmajor;
  const float wb = std::sqrt(3.f / kDim);  // bf16 matrices over the hidden: uniform, output rms ~ the input's
  embed = S.bf16((size_t)kVocabRank * kDim, 0.f, 1.f);
  head = S.proj(WFmt::kBF16, kVocabRank, kDim);
  norm_w = S.bf16(kDim, 1.f, 0.1f);
  rope_positions = opt.max_ctx;
  uint32_t* rt = S.alloc<uint32_t>((size_t)rope_positions * 32);
  k_rope<<<(unsigned)(((size_t)rope_positions * 32 + 255) / 256), 256>>>(rt, rope_positions);
  rope = rt;
  gate_w[0] = S.bf16(kDim, 0.f, 0.01f), gate_w[1] = S.bf16(kDim, 0.f, 0.01f);
  gate_b[0] = S.bf16(1, 0.f, 0.5f), gate_b[1] = S.bf16(1, 0.f, 0.5f);
  const SynthPools pools = synth_pools(so);
  int nmoe = 0;
  for (int l = 0; l < kCacheLayers; ++l) {
    detail::LayerW& w = lw[l];
    const WFmt f4 = WFmt::kNVFP4, bf = WFmt::kBF16;
    w.attn_norm = S.bf16(kDim, 1.f, 0.1f);
    w.ffn_norm = S.bf16(kDim, 1.f, 0.1f);
    w.q_norm = S.bf16(kQLora, 1.f, 0.1f);
    w.kv_norm = S.bf16(kKvLora, 1.f, 0.1f);
    w.q_a = S.proj(f4, kXQa, kDim);
    w.kv_a = S.proj(f4, kXKv + kXRope, kDim);
    w.q_b = S.proj(f4, kOProjK, kQLora);
    w.w_uk = S.proj(bf, kHeads * kKvLora, kNope);
    w.w_uv = S.proj(f4, kOProjK, kKvLora);
    w.o_proj = S.proj(f4, kDim, kOProjK, 0.5f);  // the four ranks' partials add
    if (full_layer(l)) {
      w.wk = S.proj(bf, kXWk, kDim);
      w.k_norm_w = S.bf16(kIdxDim, 1.f, 0.1f);
      w.k_norm_b = S.bf16(kIdxDim, 0.f, 0.1f);
      w.iq_b = S.proj(bf, kIdxHeadsRank * kIdxDim, kQLora);
      w.wproj = S.bf16((size_t)kIdxHeadsRank * kDim, 0.f, wb);
    }
    if (dense_layer(l)) {
      w.gate_up = S.proj(f4, 2 * kDenseInterRank, kDim);
      w.down = S.proj(f4, kDim, kDenseInterRank, 0.5f);
      continue;
    }
    w.router = S.bf16((size_t)gx::kE * kDim, 0.f, wb);
    w.router_bias = S.f32(gx::kE, 0.f, 0.5f);
    w.sh_gate_up = S.proj(f4, 2 * kSharedInterRank, kDim);
    w.sh_down = S.proj(f4, kDim, kSharedInterRank, 0.5f);
    w.moe.pool = pools.pool[nmoe % pools.pool.size()], w.moe.desc = pools.desc[nmoe % pools.desc.size()];
    ++nmoe;
    w.moe.fmt = gx::kNVFP4;
    w.exp_bytes = pools.exp_bytes;
  }
  mtp.enorm = S.bf16(kDim, 1.f, 0.1f);
  mtp.hnorm = S.bf16(kDim, 1.f, 0.1f);
  mtp.head_norm = S.bf16(kDim, 1.f, 0.1f);
  mtp.eh = S.proj(WFmt::kBF16, kEhRows, kEhK);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  wbytes = S.bytes;
  synth_experts = true;
}

// ---- a rank file ----------------------------------------------------------------------------------------------

namespace {
struct Binder {
  glw::WeightFile& wf;
  size_t bytes = 0;
  const char* path() const { return wf.path().c_str(); }
  const glw::DeviceTensor& find(const std::string& n) const {
    const glw::DeviceTensor* t = wf.find(n);
    if (!t) die("model: %s: no tensor %s", path(), n.c_str());
    if (t->reserved() || !t->data) die("model: %s: %s is not loaded", path(), n.c_str());
    return *t;
  }
  const void* get(const std::string& n, size_t want, glw::Layout lay) {
    const glw::DeviceTensor& t = find(n);
    if (t.bytes != want)
      die("model: %s: %s has %llu bytes, the kernels want %zu", path(), n.c_str(), (unsigned long long)t.bytes, want);
    if (t.layout != lay)
      die("model: %s: %s is laid out %s, the kernels want %s", path(), n.c_str(), glw::layout_name(t.layout), glw::layout_name(lay));
    bytes += t.bytes;
    return t.data;
  }
  const uint16_t* bf(const std::string& n, size_t elems) {
    if (find(n).dtype != glw::DType::BF16) die("model: %s: %s is not BF16", path(), n.c_str());
    return static_cast<const uint16_t*>(get(n, elems * 2, glw::Layout::Natural));
  }
  Proj bt(const std::string& n, int N, int K) {  // BF16 in kBF16T order
    const glw::DeviceTensor& t = find(n);
    if (t.dtype != glw::DType::BF16 || t.ndim != 2 || t.shape[0] != N || t.shape[1] != K)
      die("model: %s: %s is not BF16 [%d][%d]", path(), n.c_str(), N, K);
    Proj w;
    w.fmt = WFmt::kBF16T, w.n = N, w.k = K, w.w = get(n, (size_t)N * K * 2, glw::Layout::Bf16Tile);
    return w;
  }
  Proj q4(const std::string& n, int N, int K) {
    const glw::DeviceTensor& t = find(n);
    if (t.dtype != glw::DType::U8 || t.ndim != 3 || t.shape[0] != N / 8 || t.shape[1] != K / 512 || t.shape[2] != ::glm::kNvfp4Blk)
      die("model: %s: %s is not an NVFP4 tile of [%d][%d]", path(), n.c_str(), N, K);
    Proj w;
    w.fmt = WFmt::kNVFP4, w.n = N, w.k = K, w.s2[0] = t.s2[0], w.s2[1] = t.s2[1];
    if (!(w.s2[0] > 0.f && w.s2[1] > 0.f && std::isfinite(w.s2[0]) && std::isfinite(w.s2[1])))
      die("model: %s: %s: weight_scale_2 %g, %g", path(), n.c_str(), w.s2[0], w.s2[1]);
    w.w = get(n, ::glm::weight_bytes(w.fmt, N, K), glw::Layout::Nvfp4Tile);
    return w;
  }
};
}  // namespace

size_t detail::bind_layer(glw::WeightFile& wf, int l, detail::LayerW& w) {
  using namespace ::glm;
  Binder B{wf};
  const std::string p = "layers." + std::to_string(l) + ".";
  w.attn_norm = B.bf(p + "attn_norm.weight", kDim);
  w.ffn_norm = B.bf(p + "ffn_norm.weight", kDim);
  w.q_norm = B.bf(p + "attn.q_norm.weight", kQLora);
  w.kv_norm = B.bf(p + "attn.kv_norm.weight", kKvLora);
  w.q_a = B.q4(p + "attn.q_a.weight", kXQa, kDim);
  w.kv_a = B.q4(p + "attn.kv_a.weight", kXKv + kXRope, kDim);
  w.q_b = B.q4(p + "attn.q_b.weight", kOProjK, kQLora);
  w.w_uk = B.bt(p + "attn.w_uk.weight", kHeads * kKvLora, kNope);
  w.w_uv = B.q4(p + "attn.w_uv.weight", kOProjK, kKvLora);
  w.o_proj = B.q4(p + "attn.o_proj.weight", kDim, kOProjK);
  if (full_layer(l)) {
    w.wk = B.bt(p + "indexer.wk.weight", kXWk, kDim);
    w.k_norm_w = B.bf(p + "indexer.k_norm.weight", kIdxDim);
    w.k_norm_b = B.bf(p + "indexer.k_norm.bias", kIdxDim);
    w.iq_b = B.bt(p + "indexer.wq_b.weight", kIdxHeadsRank * kIdxDim, kQLora);
    w.wproj = B.bf(p + "indexer.weights_proj.weight", (size_t)kIdxHeadsRank * kDim);
  }
  if (dense_layer(l)) {
    w.gate_up = B.q4(p + "mlp.gate_up.weight", 2 * kDenseInterRank, kDim);
    w.down = B.q4(p + "mlp.down.weight", kDim, kDenseInterRank);
    return B.bytes;
  }
  w.router = B.bf(p + "router.weight", (size_t)gx::kE * kDim);
  w.router_bias = static_cast<const float*>(B.get(p + "router.bias", gx::kE * 4, glw::Layout::Natural));
  w.sh_gate_up = B.q4(p + "shared.gate_up.weight", 2 * kSharedInterRank, kDim);
  w.sh_down = B.q4(p + "shared.down.weight", kDim, kSharedInterRank);
  // the routed pool: 256 entries back to back from expert 0's
  const size_t gu = gx::mat_bytes(gx::kNVFP4, gx::kI, gx::kH), eb = 2 * gu + gx::mat_bytes(gx::kNVFP4, gx::kH, gx::kI);
  w.moe.fmt = gx::kNVFP4;
  w.exp_bytes = (double)eb;
  for (int e = 0; e < gx::kE; ++e) {
    const std::string n = p + "experts." + std::to_string(e);
    const uint8_t* d = static_cast<const uint8_t*>(B.get(n, eb, glw::Layout::ExpertPool));
    if (e == 0) w.moe.pool = d;
    if (d != w.moe.pool + (size_t)e * eb || B.find(n).fmt != 0)
      die("model: %s: %s is not where the pool puts it, or not NVFP4", B.path(), n.c_str());
  }
  w.moe.desc = static_cast<const gx::MatDesc*>(B.get(p + "experts.desc", (size_t)gx::kE * 3 * sizeof(gx::MatDesc), glw::Layout::Natural));
  std::vector<gx::MatDesc> hd((size_t)gx::kE * 3);
  CUDA_CHECK(cudaMemcpy(hd.data(), w.moe.desc, hd.size() * sizeof(gx::MatDesc), cudaMemcpyDeviceToHost));
  for (int i = 0; i < gx::kE * 3; ++i)
    if (!gx::desc_ok(hd[i], gx::kNVFP4) || hd[i].off != (size_t)(i / 3) * eb + (size_t)(i % 3) * gu)
      die("model: %s: layer %d expert %d matrix %d: a bad descriptor", B.path(), l, i / 3, i % 3);
  return B.bytes;
}

void detail::bind_globals(glw::WeightFile& wf, detail::GlobalW& g) {
  using namespace ::glm;
  Binder B{wf};
  g.embed = B.bf("embed.weight", (size_t)kVocabRank * kDim);
  g.head = B.bt("head.weight", kVocabRank, kDim);
  g.norm_w = B.bf("norm.weight", kDim);
  for (int c = 0; c < kCycles; ++c) {
    g.gate_w[c] = B.bf("loop.gate" + std::to_string(c) + ".weight", kDim);
    g.gate_b[c] = B.bf("loop.gate" + std::to_string(c) + ".bias", 1);
  }
  g.rope_positions = (int)B.find("rope.table").shape[0];
  g.rope = static_cast<const uint32_t*>(B.get("rope.table", (size_t)g.rope_positions * 32 * 4, glw::Layout::Natural));
  g.bytes = B.bytes;
}

void Model::Impl::bind_file(glw::WeightFile& wf) {
  using namespace ::glm;
  detail::GlobalW g;
  detail::bind_globals(wf, g);
  embed = g.embed, head = g.head, norm_w = g.norm_w, rope = g.rope, rope_positions = g.rope_positions;
  for (int c = 0; c < kCycles; ++c) gate_w[c] = g.gate_w[c], gate_b[c] = g.gate_b[c];
  if (rope_positions < opt.max_ctx) die("model: the RoPE table covers %d positions, max_ctx is %d", rope_positions, opt.max_ctx);
  wbytes += g.bytes;
  for (int l = 0; l < kCacheLayers; ++l) wbytes += detail::bind_layer(wf, l, lw[l]);
  real_expert_layers = kCacheLayers - kDenseLayers;
  Binder B{wf};
  const std::string m = "layers.78.mtp.";
  mtp.enorm = B.bf(m + "enorm.weight", kDim);
  mtp.hnorm = B.bf(m + "hnorm.weight", kDim);
  mtp.head_norm = B.bf(m + "head_norm.weight", kDim);
  mtp.eh = B.bt(m + "eh_proj.weight", kEhRows, kEhK);
  wbytes += B.bytes;
}

void Model::fill_cache(int slot, int n, uint64_t seed) {
  Impl& I = *d_;
  if (slot < 0 || slot >= I.opt.slots || n < 0 || n > I.opt.max_ctx || (size_t)slot * I.stride + n > I.pool_positions())
    die("model: fill_cache(%d, %d)", slot, n);
  if (n == 0) return;
  const int B = 8192;  // positions at a time, random entries through the cache's own writers
  uint16_t *e = detail::dalloc<uint16_t>((size_t)B * ::glm::kLat), *k = detail::dalloc<uint16_t>((size_t)B * ::glm::kIdxDim);
  int *pos = detail::dalloc<int>(B), *sl = detail::dalloc<int>(B);
  std::vector<int> hp(B), hs(B, slot);
  CUDA_CHECK(cudaMemcpy(sl, hs.data(), B * 4, cudaMemcpyHostToDevice));
  for (int b = 0; b < n; b += B) {
    const int m = std::min(B, n - b);
    for (int i = 0; i < m; ++i) hp[i] = b + i;
    CUDA_CHECK(cudaMemcpy(pos, hp.data(), m * 4, cudaMemcpyHostToDevice));
    for (int i = 0; i < kKvCaches; ++i) {
      const int l = pass_at(i).layer;
      k_fill_bf16<<<grid_of((size_t)m * ::glm::kLat), 256, 0, I.st>>>(e, (size_t)m * ::glm::kLat, seed * 131 + i + 1000ull * b, 0.f, 1.f);
      shard_write(e, pos, sl, m, I.rank, true, I.shard_of(i), I.st);
      if (!full_layer(l) || pass_at(i).cycle == 1) continue;
      k_fill_bf16<<<grid_of((size_t)m * ::glm::kIdxDim), 256, 0, I.st>>>(k, (size_t)m * ::glm::kIdxDim, seed * 977 + i + 1000ull * b, 0.f, 1.f);
      shard_write_key(k, pos, sl, m, I.rank, I.ik_of(l), I.st);
    }
    CUDA_CHECK(cudaStreamSynchronize(I.st));
  }
  for (void* p : {(void*)e, (void*)k, (void*)pos, (void*)sl}) CUDA_CHECK(cudaFree(p));
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaStreamSynchronize(I.st));
}

}  // namespace glm::model
