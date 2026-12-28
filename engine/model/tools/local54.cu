// The whole model on one GPU: four virtual ranks, the layers streamed from the rank files, the engine's own binding and
// decode kernels, the split NVFP4 cache, both loop cycles; the collectives done in memory. Checked against ref54.py.
//   local54 GLWDIR TOKENS.i32 REFDIR [--bf16-cache] [--passes N]
// Layers are the outer loop: every 16-row step of the prompt goes through a layer before the next is loaded.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <vector>
#include "attn/launch.h"
#include "attn/shard_attn.h"
#include "model/impl.h"
#include "weights/loader.h"
using namespace glm;
using namespace glm::model;
using namespace glm::model::detail;

template <class T> static std::vector<T> file(const std::string& p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f) die("local54: %s", p.c_str());
  std::vector<T> v((size_t)f.tellg() / sizeof(T));
  f.seekg(0), f.read((char*)v.data(), v.size() * sizeof(T));
  return v;
}
__device__ __forceinline__ uint16_t rb(float x) { return __bfloat16_as_ushort(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float ub(uint16_t x) { return __bfloat162float(__ushort_as_bfloat16(x)); }
// h = bf16(h + (((p0 + p1) + p2) + p3))
__global__ void k_addsum(const float* p, size_t rank_stride, uint16_t* h, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    h[i] = rb(ub(h[i]) + (((p[i] + p[rank_stride + i]) + p[2 * rank_stride + i]) + p[3 * rank_stride + i]));
}
// A region's start: commit the cycle that ends (h = ci + beta (h - ci)), then the next cycle's beta and input.
__global__ void k_region(uint16_t* h, uint16_t* ci, float* beta, bool commit, const uint16_t* gw, const uint16_t* gb) {
  uint16_t* x = h + (size_t)blockIdx.x * kDim;
  uint16_t* c = ci + (size_t)blockIdx.x * kDim;
  float ss = 0.f, d = 0.f;
  if (commit)
    for (int i = 0; i < kDim; ++i) x[i] = rb(ub(c[i]) + beta[blockIdx.x] * (ub(x[i]) - ub(c[i])));
  if (!gw) return;
  for (int i = 0; i < kDim; ++i) ss += ub(x[i]) * ub(x[i]), c[i] = x[i];
  const float s = rsqrtf(ss / kDim + 1.1920929e-7f);
  for (int i = 0; i < kDim; ++i) d += ub(x[i]) * s * ub(gw[i]);
  beta[blockIdx.x] = 1.f / (1.f + expf(-(d + ub(gb[0]))));
}

int main(int argc, char** argv) {
  if (argc < 4) die("local54 GLWDIR TOKENS REFDIR [--bf16-cache] [--passes N]");
  const std::string dir = argv[1], ref = argv[3];
  bool q4 = true;
  int passes = kPasses;
  for (int i = 4; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--bf16-cache") q4 = false;
    else if (a == "--passes") passes = atoi(argv[++i]);
  }
  const auto tok = file<int32_t>(argv[2]);
  const int M = (int)tok.size(), RM = glm::model::kMaxRows, TP = kTP;
  cudaStream_t st = nullptr;
  auto t0 = std::chrono::steady_clock::now();
  auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
  auto open = [&](int r, auto sel) {
    auto w = std::make_unique<glw::WeightFile>(dir + "/rank" + std::to_string(r) + ".glw", r, TP);
    glw::LoadOptions o;
    o.select = sel, o.chunk = 16u << 20;
    w->load(o);
    return w;
  };
  std::unique_ptr<glw::WeightFile> gf[4];
  GlobalW g[4];
  for (int r = 0; r < TP; ++r) {
    gf[r] = open(r, [](const glw::DeviceTensor& t) { return t.layer == glw::kGlobal; });
    bind_globals(*gf[r], g[r]);
  }
  uint16_t* h = dalloc<uint16_t>((size_t)M * kDim);
  uint16_t* ci = dalloc<uint16_t>((size_t)M * kDim);
  float* beta = dalloc<float>(M);
  for (int i = 0; i < M; ++i)
    CUDA_CHECK(cudaMemcpyAsync(h + (size_t)i * kDim, g[tok[i] / kVocabRank].embed + (size_t)(tok[i] % kVocabRank) * kDim, kDim * 2, cudaMemcpyDeviceToDevice, st));
  int* pos = dalloc<int>(M);
  { std::vector<int> p(M); for (int i = 0; i < M; ++i) p[i] = i; CUDA_CHECK(cudaMemcpy(pos, p.data(), M * 4, cudaMemcpyHostToDevice)); }

  const size_t eb = entry_bytes(q4), ql = (size_t)M / 4 + 1;
  uint8_t* kv[kPasses][4] = {};
  uint16_t* ikk[4];
  for (auto& p : ikk) p = dalloc<uint16_t>(ql * kIdxDim);
  const size_t ld = ((size_t)M + 1023) / 1024 * 1024;
  uint16_t *xn = dalloc<uint16_t>((size_t)RM * kDim), *xg = dalloc<uint16_t>((size_t)RM * TP * kXRows), *qr = dalloc<uint16_t>((size_t)RM * kQLora);
  uint16_t *q = dalloc<uint16_t>((size_t)RM * kOProjK), *ql1 = dalloc<uint16_t>((size_t)RM * kOProjK * 2), *qla = dalloc<uint16_t>((size_t)RM * 64 * kKvLora);
  uint16_t *qro = dalloc<uint16_t>((size_t)RM * 64 * kRope), *iq = dalloc<uint16_t>((size_t)RM * kIdxHeads * kIdxDim);
  uint16_t *ent = dalloc<uint16_t>((size_t)RM * kLat), *key = dalloc<uint16_t>((size_t)RM * kIdxDim);
  uint16_t *v = dalloc<uint16_t>((size_t)16 * RM * kHeads * kKvLora), *vm = dalloc<uint16_t>((size_t)4 * RM * kHeads * kKvLora);
  float *ml = dalloc<float>((size_t)16 * RM * kHeads * 2), *mm = dalloc<float>((size_t)4 * RM * kHeads * 2), *iw = dalloc<float>((size_t)RM * kIdxHeads);
  uint16_t *u = dalloc<uint16_t>((size_t)RM * kOProjK * 2), *o = dalloc<uint16_t>((size_t)RM * kOProjK), *hm = dalloc<uint16_t>((size_t)RM * kDenseInterRank);
  float *part = dalloc<float>((size_t)TP * RM * kDim), *ys = dalloc<float>((size_t)RM * kDim), *gl = dalloc<float>((size_t)RM * gx::kE), *rw = dalloc<float>((size_t)RM * gx::kTopK);
  int* ridx = dalloc<int>((size_t)RM * gx::kTopK);
  void* ws = dalloc<uint8_t>(gx::decode_ws_bytes());
  float* scores = dalloc<float>((size_t)RM * ld);
  uint32_t* work = dalloc<uint32_t>(index_scratch_words(RM));
  int *cp1 = dalloc<int>((size_t)RM * kTopK), *cp = dalloc<int>((size_t)RM * 4 * kTopK);
  uint32_t *ck1 = dalloc<uint32_t>((size_t)RM * kTopK), *ck = dalloc<uint32_t>((size_t)RM * 4 * kTopK);
  // the keys every step reads on every rank: [cycle 1's lists beside those without the window]
  const size_t K1 = (size_t)kShardMaxKeys;
  uint32_t* keys[2] = {dalloc<uint32_t>((size_t)M * 4 * K1), nullptr};
  int* nk[2] = {dalloc<int>((size_t)M * 4), dalloc<int>((size_t)M * 4)};
  std::vector<uint32_t*> loopk;  // cycle 1's lists, one table a top-k group of the loop (26, 30, ... 50)
  std::vector<int*> loopn;
  ShardScratch sc;
  sc.o = dalloc<float>((size_t)RM * 4 * sc.splits * kHeads * kKvLora), sc.ml = dalloc<float>((size_t)RM * 4 * sc.splits * kHeads * 2);
  auto cpy2 = [&](void* d, size_t dp, const void* s, size_t sp, size_t w, size_t n) {
    CUDA_CHECK(cudaMemcpy2DAsync(d, dp, s, sp, w, n, cudaMemcpyDeviceToDevice, st));
  };

  const auto rh = file<float>(ref + "/hidden.f32");
  const int saved = std::min(32, M) + (M - std::max(32, std::min(M, M - 32) < 32 ? 32 : M - 32));
  std::vector<int> rows;
  for (int i = 0; i < std::min(32, M); ++i) rows.push_back(i);
  for (int i = std::max(32, M - 32); i < M; ++i) rows.push_back(i);
  (void)saved;
  passes = std::min(passes, (int)(rh.size() / rows.size() / kDim));
  std::printf("%d tokens, %d passes, %s cache\n", M, passes, q4 ? "NVFP4" : "BF16");
  for (int i = 0; i < passes; ++i) {
    const Pass P = pass_of(i);
    const int l = P.layer;
    const bool full = full_layer(l) && P.cycle != 1, win = P.cycle == 1;
    if (i == kPrelude || i == kPrelude + kLoop || i == kPrelude + 2 * kLoop) {
      const int c = (i - kPrelude) / kLoop;
      k_region<<<M, 1, 0, st>>>(h, ci, beta, c > 0, c < kCycles ? g[0].gate_w[c] : nullptr, c < kCycles ? g[0].gate_b[c] : nullptr);
      CUDA_CHECK(cudaGetLastError());
    }
    std::unique_ptr<glw::WeightFile> wf[4];
    LayerW w[4];
    for (int r = 0; r < TP; ++r) {
      wf[r] = open(r, [l](const glw::DeviceTensor& t) { return t.layer == (uint32_t)l; });
      bind_layer(*wf[r], l, w[r]);
      kv[i][r] = dalloc<uint8_t>(ql * eb);
    }
    if (full && P.cycle == 0) loopk.push_back(dalloc<uint32_t>((size_t)M * 4 * K1)), loopn.push_back(dalloc<int>((size_t)M * 4));
    const int grp = win ? (l - kPrelude) / 4 : -1;
    for (int a = 0; a < M; a += RM) {
      const int R = std::min(RM, M - a), xr = full_layer(l) ? kXRows : kXRowsShared;
      const int* p = pos + a;
      uint16_t* hh = h + (size_t)a * kDim;
      rmsnorm(hh, kDim, w[0].attn_norm, kNormEps, kDim, xn, kDim, R, st);
      for (int r = 0; r < TP; ++r) {
        GemvSeg s[3];
        const int ns = w[r].xsegs(xg + (size_t)r * xr, TP * xr, s);
        gemv(xn, kDim, R, kDim, s, ns, GemvOut::kBF16, 4, st);
        if (full) index_weights(xn, R, w[r].wproj, kIdxHeadsRank, iw + kIdxHeadsRank * r, kIdxHeads, st);
      }
      PrepArgs pa;
      pa.xg = xg, pa.xrows = xr, pa.pos = p, pa.rope = g[0].rope, pa.q_norm = w[0].q_norm, pa.kv_norm = w[0].kv_norm, pa.qr = qr;
      pa.kv.kv = ent - (size_t)a * kLat;  // rows at a .. a + R - 1 land in ent
      if (full) pa.k_norm_w = w[0].k_norm_w, pa.k_norm_b = w[0].k_norm_b, pa.ik.k = reinterpret_cast<uint8_t*>(key - (size_t)a * kIdxDim);
      attn_prep(pa, R, st);
      for (int r = 0; r < TP; ++r) {
        shard_write(ent, p, nullptr, R, r, q4, ShardCache{kv[i][r], 0, 0}, st);
        IdxCache c;
        c.k = reinterpret_cast<uint8_t*>(ikk[r]);
        if (full) shard_write_key(key, p, nullptr, R, r, c, st);
      }
      for (int r = 0; r < TP; ++r) {
        const GemvSeg s = w[r].q_b.seg(q, kOProjK);
        gemv(qr, kQLora, R, kQLora, &s, 1, GemvOut::kBF16, 1, st);
        if (full) {
          const GemvSeg k = w[r].iq_b.seg(iq + (size_t)r * kIdxHeadsRank * kIdxDim, kIdxHeads * kIdxDim);
          gemv(qr, kQLora, R, kQLora, &k, 1, GemvOut::kBF16, 1, st);
        }
        GemvSeg uk = w[r].w_uk.seg(ql1, kHeads * kKvLora);
        uk.group_rows = kKvLora, uk.x_group = kQkDim;
        gemv(q, kOProjK, R, kNope, &uk, 1, GemvOut::kBF16, 1, st);
        cpy2(qla + (size_t)r * kHeads * kKvLora, 64 * kKvLora * 2, ql1, kHeads * kKvLora * 2, kHeads * kKvLora * 2, R);
        for (int k = 0; k < R; ++k)
          cpy2(qro + ((size_t)k * 64 + r * kHeads) * kRope, kRope * 2, q + (size_t)k * kOProjK + kNope, kQkDim * 2, kRope * 2, kHeads);
      }
      if (full) {
        for (int r = 0; r < TP; ++r) {
          IdxCache c;
          c.k = reinterpret_cast<uint8_t*>(ikk[r]);
          index_select(IdxQuery{iq, iw}, p, nullptr, R, g[0].rope, c, 0, index_owner(r), IdxScratch{scores, ld, work}, cp1, ck1, st);
          cpy2(cp + (size_t)r * kTopK, 4 * kTopK * 4, cp1, kTopK * 4, kTopK * 4, R);
          cpy2(ck + (size_t)r * kTopK, 4 * kTopK * 4, ck1, kTopK * 4, kTopK * 4, R);
        }
        for (int r = 0; r < TP; ++r) {
          index_merge_own(cp, ck, p, R, r, false, keys[0] + ((size_t)a * 4 + r * R) * K1, nk[0] + a * 4 + r * R, st);
          if (P.cycle == 0) index_merge_own(cp, ck, p, R, r, true, loopk.back() + ((size_t)a * 4 + r * R) * K1, loopn.back() + a * 4 + r * R, st);
        }
      }
      for (int r = 0; r < TP; ++r) {
        const uint32_t* kk = (win ? loopk[grp] : keys[0]) + ((size_t)a * 4 + r * R) * K1;
        const int* nn = (win ? loopn[grp] : nk[0]) + a * 4 + r * R;
        const ShardCache own{kv[i][r], 0, 0}, first{win ? kv[i - kLoop][r] : nullptr, 0, 0};
        shard_attn(qla, qro, p, nullptr, g[0].rope, q4, win ? first : own, win ? own : ShardCache{}, kk, nn, R, sc,
                   v + (size_t)r * 4 * R * kHeads * kKvLora, ml + (size_t)r * 4 * R * kHeads * 2, st);
      }
      for (int r = 0; r < TP; ++r) {  // the all-to-all to head rank r, the merge, W_UV, o_proj
        const size_t vb = (size_t)R * kHeads * kKvLora, mb = (size_t)R * kHeads * 2;
        cpy2(vm, vb * 2, v + r * vb, 4 * vb * 2, vb * 2, 4);
        cpy2(mm, mb * 4, ml + r * mb, 4 * mb * 4, mb * 4, 4);
        shard_merge(vm, mm, R, u, st);
        GemvSeg uv = w[r].w_uv.seg(o, kOProjK);
        uv.group_rows = kVDim, uv.x_group = kKvLora;
        gemv(u, kHeads * kKvLora, R, kKvLora, &uv, 1, GemvOut::kBF16, 1, st);
        const GemvSeg op = w[r].o_proj.seg(part + (size_t)r * RM * kDim, kDim);
        gemv(o, kOProjK, R, kOProjK, &op, 1, GemvOut::kF32, 1, st);
      }
      k_addsum<<<64, 256, 0, st>>>(part, (size_t)RM * kDim, hh, R * kDim);
      rmsnorm(hh, kDim, w[0].ffn_norm, kNormEps, kDim, xn, kDim, R, st);
      for (int r = 0; r < TP; ++r) {
        float* y = part + (size_t)r * RM * kDim;
        if (dense_layer(l)) {
          const GemvSeg s = w[r].gate_up.seg(hm, kDenseInterRank), d = w[r].down.seg(y, kDim);
          gemv(xn, kDim, R, kDim, &s, 1, GemvOut::kSwiGLU, 1, st);
          gemv(hm, kDenseInterRank, R, kDenseInterRank, &d, 1, GemvOut::kF32, 1, st);
          continue;
        }
        if (r == 0) {
          GemvSeg s;
          s.fmt = WFmt::kBF16, s.w = w[0].router, s.n = gx::kE, s.y = gl, s.ldy = gx::kE;
          gemv(xn, kDim, R, kDim, &s, 1, GemvOut::kF32, 4, st);
          gx::route(gl, w[0].router_bias, R, ridx, rw, st, false);
        }
        const GemvSeg s = w[r].sh_gate_up.seg(hm, kSharedInterRank), d = w[r].sh_down.seg(ys, kDim);
        gemv(xn, kDim, R, kDim, &s, 1, GemvOut::kSwiGLU, gx::kShParts, st);
        gemv(hm, kSharedInterRank, R, kSharedInterRank, &d, 1, GemvOut::kF32, 1, st);
        gx::DecodeCfg dc;
        dc.pdl = false, dc.ysum = true;
        gx::moe_decode(w[r].moe, reinterpret_cast<const __nv_bfloat16*>(xn), ridx, rw, R, ws, y, ys, st, dc);
      }
      k_addsum<<<64, 256, 0, st>>>(part, (size_t)RM * kDim, hh, R * kDim);
      CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaStreamSynchronize(st));
    // against the reference: |x - y| / |y| a row
    std::vector<uint16_t> hv(kDim);
    double worst = 0, mean = 0;
    int wr = 0;
    for (size_t k = 0; k < rows.size(); ++k) {
      CUDA_CHECK(cudaMemcpy(hv.data(), h + (size_t)rows[k] * kDim, kDim * 2, cudaMemcpyDeviceToHost));
      double e = 0, n = 0;
      for (int j = 0; j < kDim; ++j) {
        const uint32_t b = (uint32_t)hv[j] << 16;
        float x;
        std::memcpy(&x, &b, 4);
        const float y = rh[((size_t)i * rows.size() + k) * kDim + j];
        e += (double)(x - y) * (x - y), n += (double)y * y;
      }
      e = std::sqrt(e / n), mean += e / rows.size();
      if (!(e <= worst)) worst = e, wr = rows[k];
    }
    if (i < 8 || i % 10 == 9 || i == passes - 1 || i == 26 || i == 54 || i == 82 || !(mean < 0.3))
      std::printf("pass %3d layer %2d cycle %2d: against PyTorch mean %.3f%%, worst %.3f%% (row %d), %.0f s\n", i, l, P.cycle, 100 * mean, 100 * worst, wr, secs()), std::fflush(stdout);
  }
  if (passes < kPasses) return 0;
  const auto top = file<int32_t>(ref + "/top1.i32");
  const auto lr = file<float>(ref + "/logits.f32");
  float* lg = dalloc<float>((size_t)RM * kVocab);
  std::vector<float> lh((size_t)RM * kVocab);
  int same = 0;
  double kl = 0;
  size_t k = 0;
  for (int a = 0; a < M; a += RM) {
    const int R = std::min(RM, M - a);
    rmsnorm(h + (size_t)a * kDim, kDim, g[0].norm_w, kNormEps, kDim, xn, kDim, R, st);
    for (int r = 0; r < TP; ++r) {
      const GemvSeg s = g[r].head.seg(lg + (size_t)r * kVocabRank, kVocab);
      gemv(xn, kDim, R, kDim, &s, 1, GemvOut::kF32, 1, st);
    }
    CUDA_CHECK(cudaMemcpy(lh.data(), lg, (size_t)R * kVocab * 4, cudaMemcpyDeviceToHost));
    for (int r = 0; r < R; ++r) {
      const float* x = &lh[(size_t)r * kVocab];
      same += (int)(std::max_element(x, x + kVocab) - x) == top[a + r];
      if (k < rows.size() && rows[k] == a + r) {
        const float* y = &lr[k++ * kVocab];
        auto lse = [](const float* z) { double m = *std::max_element(z, z + kVocab), t = 0; for (int j = 0; j < kVocab; ++j) t += std::exp(z[j] - m); return m + std::log(t); };
        const double lx = lse(x), ly = lse(y);
        for (int j = 0; j < kVocab; ++j) kl += std::exp(y[j] - ly) * ((y[j] - ly) - (x[j] - lx)) / rows.size();
      }
    }
  }
  std::printf("next token the same as PyTorch's at %d of %d positions; KL %.5f nats; %.0f s\n", same, M, kl, secs());
  return 0;
}
