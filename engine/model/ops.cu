// The runner's small kernels (ops.h).
#include <cfloat>
#include <climits>

#include "attn/launch.h"
#include "common/check.h"
#include "model/ops.h"
#include "attn/shard_attn.h"

namespace glm::model::ops {
namespace {

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_go() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ float bf2f(uint32_t b) { return __uint_as_float((b & 0xFFFFu) << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ float bfround(float f) { return bf2f(f2bf(f)); }
__device__ __forceinline__ void st_release_sys_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__global__ void k_step_in(const StepIn* ring, uint32_t* counter, const int32_t* fb, StepIn* dev) {
  pdl_wait();
  const uint32_t c = *counter;
  const StepIn* src = ring + c % kInSlots;
  const int words = sizeof(StepIn) / 4;
  for (int i = threadIdx.x; i < words; i += blockDim.x) {
    uint32_t v = reinterpret_cast<const volatile uint32_t*>(src)[i];
    if (i < kMaxRows && (int32_t)v < 0) v = (uint32_t)fb[-1 - (int32_t)v];  // tokens[] come first
    reinterpret_cast<uint32_t*>(dev)[i] = v;
  }
  __syncthreads();
  if (threadIdx.x == 0) *counter = c + 1;
  pdl_go();
}

// one block a row; 768 uint4 of a row's 6144 bf16
__global__ void k_embed_local(const uint16_t* table, const int32_t* tokens, int rank, uint16_t* ebuf) {
  pdl_wait();
  const int r = blockIdx.x;
  const int t = tokens[r] - rank * kVocabRank;
  uint4* o = reinterpret_cast<uint4*>(ebuf + ((size_t)r * kRanks + rank) * kDim);
  const bool mine = t >= 0 && t < kVocabRank;
  const uint4* in = reinterpret_cast<const uint4*>(table + (size_t)(mine ? t : 0) * kDim);
  for (int i = threadIdx.x; i < kDim / 8; i += blockDim.x) o[i] = mine ? in[i] : make_uint4(0, 0, 0, 0);
  pdl_go();
}

__global__ void k_embed_pick(const uint16_t* ebuf, const int32_t* tokens, const int32_t* pos, int zero_pos0, uint16_t* out) {
  pdl_wait();
  const int r = blockIdx.x;
  int k = tokens[r] / kVocabRank;
  k = k < 0 ? 0 : k > kRanks - 1 ? kRanks - 1 : k;
  const bool zero = zero_pos0 && pos[r] == 0;
  const uint4* in = reinterpret_cast<const uint4*>(ebuf + ((size_t)r * kRanks + k) * kDim);
  uint4* o = reinterpret_cast<uint4*>(out + (size_t)r * kDim);
  for (int i = threadIdx.x; i < kDim / 8; i += blockDim.x) o[i] = zero ? make_uint4(0, 0, 0, 0) : in[i];
  pdl_go();
}

__global__ void k_mtp_tokens(const StepIn* in, const int32_t* fb, int R, int32_t* tok, int32_t* pos, int32_t* sel,
                             int32_t* acc) {
  pdl_wait();
  if (threadIdx.x == 0) {  // at most 16 rows: one thread, session by session
    const bool spec = in->spec != 0;
    for (int b = 0; b < R;) {
      const int s = in->sess[b];
      int e = b + 1;
      while (e < R && in->sess[e] == s) ++e;
      int a = 0;
      if (spec)
        while (b + a + 1 < e && fb[b + a] == in->tokens[b + a + 1]) ++a;
      else
        a = e - b - 1;
      sel[s] = b + a, acc[s] = a;
      for (int r = b; r < e; ++r) tok[r] = r < b + a ? in->tokens[r + 1] : fb[r], pos[r] = in->pos[r];
      b = e;
    }
  }
  pdl_go();
}

// one block a row: 256 threads, 24 columns each
__global__ void k_loop_edge(uint16_t* h, uint16_t* ci, float* beta, bool commit, const uint16_t* gw, const uint16_t* gb) {
  __shared__ float a[256], b[256];
  pdl_wait();
  const int r = blockIdx.x, t = threadIdx.x;
  auto f = [](uint16_t v) { return __bfloat162float(__ushort_as_bfloat16(v)); };
  uint16_t *x = h + (size_t)r * kDim + t * 24, *c = ci + (size_t)r * kDim + t * 24;
  const float bt = beta[r];
  float ss = 0.f, d = 0.f;
  for (int i = 0; i < 24; ++i) {
    uint16_t v = x[i];
    if (commit) {
      const float y = f(c[i]);
      v = __bfloat16_as_ushort(__float2bfloat16_rn(y + bt * (f(v) - y)));
      x[i] = v;
    }
    if (gw) c[i] = v, ss += f(v) * f(v), d += f(v) * f(gw[t * 24 + i]);
  }
  if (gw) {
    a[t] = ss, b[t] = d;
    __syncthreads();
    for (int n = 128; n; n >>= 1) {
      if (t < n) a[t] += a[t + n], b[t] += b[t + n];
      __syncthreads();
    }
    if (t == 0) beta[r] = 1.f / (1.f + expf(-(b[0] * rsqrtf(a[0] / kDim + 1.1920929e-7f) + f(gb[0]))));
  }
  pdl_go();
}
__global__ void k_take_qrope(const uint16_t* q, uint16_t* qr, int rank) {
  pdl_wait();
  const int r = blockIdx.x, hd = threadIdx.x / 32, j = threadIdx.x % 32;  // 16 heads x 32 pairs
  reinterpret_cast<uint32_t*>(qr + (rank < 0 ? (size_t)r * 16 + hd : (size_t)r * 64 + rank * 16 + hd) * 64)[j] =
      reinterpret_cast<const uint32_t*>(q + ((size_t)r * 16 + hd) * 256 + 192)[j];
  pdl_go();
}
__global__ void k_pick_keys(const int32_t* sel, const uint32_t* keys, const int* n, uint32_t* ck, int* cn) {
  pdl_wait();
  const int k = blockIdx.x, r = sel[k], m = n[r];
  for (int i = threadIdx.x; i < m; i += blockDim.x)
    ck[(size_t)k * ::glm::kShardMaxKeys + i] = keys[(size_t)r * ::glm::kShardMaxKeys + i];
  if (threadIdx.x == 0) cn[k] = m;
  pdl_go();
}

// one block a session: its chain row's hidden, normed hidden and top-2048
// the axis (t, h, w) of lane l: sections 8 / 12 / 12 taken in turn, an exhausted one passed over
__device__ __forceinline__ int rope_axis(int l) { return l < 24 ? l % 3 : (0xA965 >> (2 * (l - 24))) & 3; }
__global__ void k_rope_mix(const uint32_t* rope, const int32_t* c, int n, uint32_t* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, r = i / 32, l = i % 32;
  if (r < n) out[i] = rope[(size_t)c[r * 3 + rope_axis(l)] * 32 + l];
}

__global__ void k_mtp_select(const StepIn* in, const int32_t* sel, const int32_t* pos, const uint16_t* h, const uint16_t* xn,
                             const int* topk, uint16_t* ch, uint16_t* cxn, int* ctopk, int32_t* cpos, int32_t* cslot,
                             int32_t* crr) {
  pdl_wait();
  const int s = blockIdx.x, r = sel[s], p = pos[r];
  const uint4* hi = reinterpret_cast<const uint4*>(h + (size_t)r * kDim);
  const uint4* xi = reinterpret_cast<const uint4*>(xn + (size_t)r * kDim);
  uint4* ho = reinterpret_cast<uint4*>(ch + (size_t)s * kDim);
  uint4* xo = reinterpret_cast<uint4*>(cxn + (size_t)s * kDim);
  for (int i = threadIdx.x; i < kDim / 8; i += blockDim.x) ho[i] = hi[i], xo[i] = xi[i];
  for (int i = threadIdx.x; i < ::glm::kTopK; i += blockDim.x)
    ctopk[(size_t)s * ::glm::kTopK + i] = p >= ::glm::kTopK ? topk[(size_t)r * ::glm::kTopK + i] : i;
  if (threadIdx.x == 0) cpos[s] = p, cslot[s] = in->slot[r], crr[s] = in->rr[r];
  pdl_go();
}

__global__ void k_mtp_next(const comm::glm::Cand* best, int R, int32_t* tok, int32_t* pos, int32_t* rr, int32_t* draft_k, float* lead_k) {
  pdl_wait();
  const int r = threadIdx.x;
  if (r < R) {
    tok[r] = best[2 * r].i;
    pos[r] = pos[r] + 1;
    rr[r] = rr[r] + 1;
    draft_k[r] = best[2 * r].i, lead_k[r] = best[2 * r].v - best[2 * r + 1].v;
  }
  pdl_go();
}

__device__ __forceinline__ bool better(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }

__global__ void __launch_bounds__(1024) k_local_top1(const float* logits, int vocab0, comm::glm::Cand* out) {
  pdl_wait();
  __shared__ float sv[32], sw[32];
  __shared__ int si[32], sj[32];
  const int r = blockIdx.x;
  const float* l = logits + (size_t)r * kVocabRank;
  float m = -INFINITY, w = -INFINITY;  // the best and the second
  int mi = INT_MAX, wi = INT_MAX;
  auto take = [&](float v, int id) {
    if (better(v, id, m, mi)) w = m, wi = mi, m = v, mi = id;
    else if (id != mi && better(v, id, w, wi)) w = v, wi = id;
  };
  for (int i = threadIdx.x; i < kVocabRank; i += blockDim.x) {
    const int id = vocab0 + i;
    const float v = id < kVocabUsed ? l[i] : -INFINITY;
    take(v, id);
  }
  for (int o = 16; o; o >>= 1) {
    const float ov = __shfl_xor_sync(~0u, m, o), ow = __shfl_xor_sync(~0u, w, o);
    const int oi = __shfl_xor_sync(~0u, mi, o), oj = __shfl_xor_sync(~0u, wi, o);
    take(ov, oi), take(ow, oj);
  }
  if ((threadIdx.x & 31) == 0) sv[threadIdx.x >> 5] = m, si[threadIdx.x >> 5] = mi, sw[threadIdx.x >> 5] = w, sj[threadIdx.x >> 5] = wi;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int k = 1; k < (int)(blockDim.x >> 5); ++k)
      take(sv[k], si[k]), take(sw[k], sj[k]);
    out[2 * r] = comm::glm::Cand{m, mi}, out[2 * r + 1] = comm::glm::Cand{w, wi};
  }
  pdl_go();
}

__global__ void k_publish(SampleOut* outs, const StepIn* in, const int32_t* draft, const float* lead, const int32_t* acc, int ndraft,
                          int nsess) {
  pdl_wait();
  SampleOut& o = outs[in->step % kOutSlots];
  for (int i = threadIdx.x; i < kMaxSess * kMaxDrafts; i += blockDim.x) {
    const int s = i / kMaxDrafts, k = i % kMaxDrafts;
    o.draft[s][k] = s < nsess && k < ndraft ? draft[k * kMaxSess + s] : -1;
    o.lead[s][k] = s < nsess && k < ndraft ? lead[k * kMaxSess + s] : 0.f;
  }
  for (int s = threadIdx.x; s < kMaxSess; s += blockDim.x) o.accepted[s] = s < nsess ? acc[s] : -1;
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    o.drafts = ndraft;
    __threadfence_system();
    st_release_sys_u32(&o.seq, in->step + 1);
  }
  pdl_go();
}

__global__ void k_add_rows(const uint16_t* res, const float* a, const float* b, size_t n, uint16_t* h, bool r2) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float y = r2 || b ? bfround(a[i]) : a[i];
  if (b) y = bfround(__fadd_rn(y, bfround(b[i])));
  h[i] = f2bf(__fadd_rn(bf2f(res[i]), y));
}

__global__ void k_iota(int32_t* pos, int32_t* slot, int p0, int sl, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) pos[i] = p0 + i, slot[i] = sl;
}

__global__ void k_copy_rows(const uint16_t* in, size_t ldi, uint16_t* out, size_t ldo, int cols) {
  const int r = blockIdx.x;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) out[(size_t)r * ldo + c] = in[(size_t)r * ldi + c];
}

}  // namespace

void step_in(const StepIn* ring, uint32_t* counter, const int32_t* fb, StepIn* dev, cudaStream_t s, bool pdl) {
  ::glm::launch(k_step_in, dim3(1), dim3(256), 0, s, pdl, ring, counter, fb, dev);
}
void embed_local(const uint16_t* table, const int32_t* tokens, int R, int rank, uint16_t* ebuf, cudaStream_t s, bool pdl) {
  ::glm::launch(k_embed_local, dim3(R), dim3(256), 0, s, pdl, table, tokens, rank, ebuf);
}
void embed_pick(const uint16_t* ebuf, const int32_t* tokens, const int32_t* pos, bool zero_pos0, int R, uint16_t* out,
                cudaStream_t s, bool pdl) {
  ::glm::launch(k_embed_pick, dim3(R), dim3(256), 0, s, pdl, ebuf, tokens, pos, zero_pos0 ? 1 : 0, out);
}
void mtp_tokens(const StepIn* in, const int32_t* fb, int R, int32_t* tok, int32_t* pos, int32_t* sel, int32_t* acc,
                cudaStream_t s, bool pdl) {
  ::glm::launch(k_mtp_tokens, dim3(1), dim3(32), 0, s, pdl, in, fb, R, tok, pos, sel, acc);
}
void loop_edge(uint16_t* h, uint16_t* ci, float* beta, bool commit, const uint16_t* gw, const uint16_t* gb, int R,
               cudaStream_t s, bool pdl) {
  ::glm::launch(k_loop_edge, dim3(R), dim3(256), 0, s, pdl, h, ci, beta, commit, gw, gb);
  CUDA_CHECK(cudaGetLastError());
}
void take_qrope(const uint16_t* q, uint16_t* qr, int rank, int R, cudaStream_t s, bool pdl) {
  ::glm::launch(k_take_qrope, dim3(R), dim3(512), 0, s, pdl, q, qr, rank);
  CUDA_CHECK(cudaGetLastError());
}
void pick_keys(const int32_t* sel, const uint32_t* keys, const int* n, uint32_t* ck, int* cn, int nsess, cudaStream_t s,
               bool pdl) {
  ::glm::launch(k_pick_keys, dim3(nsess), dim3(256), 0, s, pdl, sel, keys, n, ck, cn);
  CUDA_CHECK(cudaGetLastError());
}
void mtp_select(const StepIn* in, const int32_t* sel, int nsess, const int32_t* pos, const uint16_t* h, const uint16_t* xn,
                const int* topk, uint16_t* ch, uint16_t* cxn, int* ctopk, int32_t* cpos, int32_t* cslot, int32_t* crr, cudaStream_t s,
                bool pdl) {
  ::glm::launch(k_mtp_select, dim3(nsess), dim3(256), 0, s, pdl, in, sel, pos, h, xn, topk, ch, cxn, ctopk, cpos, cslot, crr);
}
void mtp_next(const comm::glm::Cand* best, int R, int32_t* tok, int32_t* pos, int32_t* rr, int32_t* draft_k, float* lead_k, cudaStream_t s, bool pdl) {
  ::glm::launch(k_mtp_next, dim3(1), dim3(32), 0, s, pdl, best, R, tok, pos, rr, draft_k, lead_k);
}
void local_top1(const float* logits, int R, int vocab0, comm::glm::Cand* out, cudaStream_t s, bool pdl) {
  ::glm::launch(k_local_top1, dim3(R), dim3(1024), 0, s, pdl, logits, vocab0, out);
}
void publish(SampleOut* outs, const StepIn* in, const int32_t* draft, const float* lead, const int32_t* acc, int ndraft, int nsess,
             cudaStream_t s, bool pdl) {
  ::glm::launch(k_publish, dim3(1), dim3(128), 0, s, pdl, outs, in, draft, lead, acc, ndraft, nsess);
}
void add_rows(const uint16_t* res, const float* a, const float* b, size_t n, uint16_t* h, cudaStream_t s, bool round2) {
  if (!n) return;
  k_add_rows<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(res, a, b, n, h, round2);
  CUDA_CHECK(cudaGetLastError());
}
void rope_mix(const uint32_t* rope, const int32_t* c, int n, uint32_t* out, cudaStream_t s) {
  if (n <= 0) return;
  k_rope_mix<<<(n + 7) / 8, 256, 0, s>>>(rope, c, n, out);
  CUDA_CHECK(cudaGetLastError());
}
void iota(int32_t* pos, int32_t* slot, int p0, int sl, int n, cudaStream_t s) {
  if (n <= 0) return;
  k_iota<<<(n + 255) / 256, 256, 0, s>>>(pos, slot, p0, sl, n);
  CUDA_CHECK(cudaGetLastError());
}
void copy_rows(const uint16_t* in, size_t ldi, uint16_t* out, size_t ldo, int n, int cols, cudaStream_t s) {
  if (n <= 0) return;
  k_copy_rows<<<n, 256, 0, s>>>(in, ldi, out, ldo, cols);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace glm::model::ops
