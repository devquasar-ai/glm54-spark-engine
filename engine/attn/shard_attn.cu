// The split-cache attention (shard_attn.h). k_shard is sparse_attn.cu's k_attn (the same block of 64 keys, MMAs,
// online softmax and P V) over a compact key list, a row's 64 heads as four groups of 16, entries BF16 or NVFP4
// widened to bf16 as they are gathered.
#include "attn/shard_attn.h"

#include <cmath>

#include "attn/attn_common.cuh"
#include "attn/launch.h"

namespace glm {
namespace {
constexpr int kBlk = 64, kRowS = kLat + 8, kPS = kBlk + 8;
constexpr size_t kSmem = (size_t)(kHeads + kBlk) * kRowS * 2 + kHeads * kPS * 2 + 2 * 4 * kHeads * 4 + kBlk * 4;
constexpr uint32_t kWinBit = 0x80000000u, kNoKey = 0xFFFFFFFFu;

__device__ __forceinline__ size_t entry_of(const ShardCache& c, int slot, uint32_t i) {
  return (size_t)slot * c.slot_stride + (c.ring ? i % (uint32_t)c.ring : i);
}

// ---- the cache writer ------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t to_e4m3(float x) {  // nearest even, saturating
  const __nv_fp8_e4m3 v(x);
  return *reinterpret_cast<const uint8_t*>(&v);
}
__device__ __forceinline__ float from_e4m3(uint32_t b) {
  __nv_fp8_e4m3 v;
  *reinterpret_cast<uint8_t*>(&v) = (uint8_t)b;
  return float(v);
}
__device__ __forceinline__ uint32_t to_e2m1(float x) {  // nearest, ties to the even code, saturating at 6
  const float a = fabsf(x);
  // steps: 0.5 up to 2, 1 up to 4, 2 up to 6
  const uint32_t c = a <= 2.f ? (uint32_t)rintf(a * 2.f) : a <= 4.f ? 2u + (uint32_t)rintf(a) : min(7u, 4u + (uint32_t)rintf(a * 0.5f));
  return c | (x < 0.f ? 8u : 0u);
}
__global__ void __launch_bounds__(32) k_shard_write(const uint16_t* src, const int* pos, const int* slot, int rank, bool q4,
                                                    ShardCache c) {
  pdl_trigger();
  pdl_wait();
  const int r = blockIdx.x, tid = threadIdx.x, p = pos[r];
  if ((p & 3) != rank) return;
  uint8_t* e = c.kv + entry_of(c, slot ? slot[r] : 0, p >> 2) * entry_bytes(q4);
  const uint16_t* x = src + (size_t)r * kLat;
  if (!q4) {
    for (int i = tid; i < kLat / 8; i += 32) reinterpret_cast<uint4*>(e)[i] = reinterpret_cast<const uint4*>(x)[i];
    return;
  }
  float v[16], mx = 0.f;  // thread = scale block
  for (int i = 0; i < 16; ++i) v[i] = bf2f(x[tid * 16 + i]), mx = fmaxf(mx, fabsf(v[i]));
  const uint32_t sb = max(to_e4m3(mx * (1.f / 6.f)), 0x08u);
  const float inv = 1.f / from_e4m3(sb);
  uint32_t w[2] = {0, 0};
  for (int i = 0; i < 16; ++i) w[i >> 3] |= to_e2m1(v[i] * inv) << (4 * (i & 7));
  reinterpret_cast<uint2*>(e)[tid] = make_uint2(w[0], w[1]);
  e[320 + 8 * (tid & 3) + (tid >> 2)] = (uint8_t)sb;
  *reinterpret_cast<uint16_t*>(e + 256 + 2 * tid) =
      (uint16_t)(to_e4m3(bf2f(x[kKvLora + 2 * tid])) | to_e4m3(bf2f(x[kKvLora + 2 * tid + 1])) << 8);
}

// ---- the key list ------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_shard_keys(const int* topk, const int* pos, int rank, bool window, uint32_t* keys,
                                                    int* n) {
  __shared__ int cnt[256];
  pdl_trigger();
  pdl_wait();
  const int r = blockIdx.x, tid = threadIdx.x, p = pos[r];
  const bool dense = p < kTopK;
  const int* tk = topk + (size_t)r * kTopK;
  uint32_t mine[8];
  int c = 0;
  for (int i = 0; i < 8; ++i) {  // consecutive entries a thread: the list stays ascending
    const int j = tid * 8 + i, q = dense ? (j <= p ? j : -1) : tk[j];
    if (q >= 0 && (q & 3) == rank) mine[c++] = (uint32_t)q >> 2;
  }
  cnt[tid] = c;
  __syncthreads();
  for (int o = 1; o < 256; o <<= 1) {
    const int v = tid >= o ? cnt[tid - o] : 0;
    __syncthreads();
    cnt[tid] += v;
    __syncthreads();
  }
  uint32_t* k = keys + (size_t)r * kShardMaxKeys;
  for (int i = 0; i < c; ++i) k[cnt[tid] - c + i] = mine[i];
  const int total = cnt[255];
  int w = 0;
  if (window) {
    const int first = max(0, p - kWindow + 1), q0 = first + ((rank - first) & 3);
    w = q0 <= p ? (p - q0) / 4 + 1 : 0;
    if (tid < w) k[total + tid] = (uint32_t)((q0 >> 2) + tid) | kWinBit;
  }
  if (tid == 0) n[r] = total + w;
}

// ---- the attention ---------------------------------------------------------------------------------------------------
struct ShardArgs {
  const uint16_t *q_lat, *q;
  const int *pos, *slot;
  const uint32_t* rope;
  const int* rr;
  ShardCache a, w;
  const uint32_t* keys;
  const int* n;
  int splits, groups;  // groups of 16 heads a row: 4, or 1 (this rank's own)
  float *po, *pml;
};

template <bool Q4>
__global__ void __launch_bounds__(128) k_shard(ShardArgs a) {
  extern __shared__ __align__(16) uint8_t smem_raw[];
  uint16_t* qs = reinterpret_cast<uint16_t*>(smem_raw);
  uint16_t* ks = qs + kHeads * kRowS;
  uint16_t* ps = ks + kBlk * kRowS;
  float* red = reinterpret_cast<float*>(ps + kHeads * kPS);
  uint32_t* key_s = reinterpret_cast<uint32_t*>(red + 2 * 4 * kHeads);
  pdl_trigger();
  pdl_wait();
  const int r = blockIdx.y / a.groups, grp = blockIdx.y % a.groups, split = blockIdx.x, heads = a.groups * kHeads;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int nk = a.n[r], slot = a.slot ? a.slot[r] : 0;
  const size_t base = ((size_t)blockIdx.y * a.splits + split) * kHeads;
  if (split * kBlk >= nk) {  // no keys: an empty partial (its o is never read)
    if (threadIdx.x < kHeads) *reinterpret_cast<float2*>(a.pml + (base + threadIdx.x) * 2) = make_float2(-1e30f, 0.f);
    return;
  }
  const uint16_t* ql = a.q_lat + ((size_t)r * heads + grp * kHeads) * kKvLora;
  for (int i = threadIdx.x; i < kHeads * kKvLora / 8; i += 128) {
    const int h = i / (kKvLora / 8), c = (i % (kKvLora / 8)) * 8;
    *reinterpret_cast<uint4*>(qs + h * kRowS + c) = *reinterpret_cast<const uint4*>(ql + h * kKvLora + c);
  }
  const uint32_t* cs = a.rope + (size_t)a.rr[r] * (kRope / 2);
  for (int i = threadIdx.x; i < kHeads * 32; i += 128) {
    const int h = i / 32, pi = i % 32;
    const uint32_t v =
        *reinterpret_cast<const uint32_t*>(a.q + ((size_t)r * heads + grp * kHeads + h) * kRope + 2 * pi);
    float lo, hi;
    rope_pair(bf2f(v), bf2f_hi(v), cs[pi], lo, hi);
    qs[h * kRowS + kKvLora + pi] = f2bf(lo);
    qs[h * kRowS + kKvLora + 32 + pi] = f2bf(hi);
  }
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
  float o[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  for (int b = split * kBlk; b < nk; b += a.splits * kBlk) {
    __syncthreads();
    if (threadIdx.x < kBlk) {
      const int i = b + threadIdx.x;
      key_s[threadIdx.x] = i < nk ? a.keys[(size_t)r * kShardMaxKeys + i] : kNoKey;
    }
    __syncthreads();
    auto entry = [&](uint32_t k) {
      const ShardCache& c = (k & kWinBit) ? a.w : a.a;
      return c.kv + entry_of(c, slot, k & ~kWinBit) * entry_bytes(Q4);
    };
    if constexpr (Q4) {
      // two threads a key, each half of its entry: 8 of the 16 pieces of 32 latent values, 32 of the rope's
      const int key = threadIdx.x >> 1, hf = threadIdx.x & 1;
      const uint32_t k = key_s[key];
      uint16_t* dst = ks + key * kRowS;
      if (k != kNoKey) {
        const uint8_t* e = entry(k);
        uint4 v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = ldg_stream128(e + 128 * hf + 16 * i);
        const uint4 rp0 = ldg_stream128(e + 256 + 32 * hf), rp1 = ldg_stream128(e + 272 + 32 * hf);
        const uint4 s0 = ldg_stream128(e + 320), s1 = ldg_stream128(e + 336);
        const uint32_t sw[4] = {hf ? s0.y : s0.x, hf ? s0.w : s0.z, hf ? s1.y : s1.x, hf ? s1.w : s1.z};  // word s % 4
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const uint32_t lo[2] = {v[i].x, v[i].z}, hi[2] = {v[i].y, v[i].w};
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            const int sb = 2 * i + q;  // of this half's 16 blocks
            uint32_t w[8];
            nvfp4x16_to_bf16(lo[q], hi[q], nvfp4_f2(sw[sb & 3] >> (8 * (sb >> 2))), w);
#pragma unroll
            for (int j = 0; j < 8; ++j) w[j] = bmul2(w[j], 0x4E804E80u);  // 2^30
            uint4* d = reinterpret_cast<uint4*>(dst + 256 * hf + 16 * sb);
            d[0] = make_uint4(w[0], w[1], w[2], w[3]);
            d[1] = make_uint4(w[4], w[5], w[6], w[7]);
          }
        }
        const uint32_t rw[8] = {rp0.x, rp0.y, rp0.z, rp0.w, rp1.x, rp1.y, rp1.z, rp1.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          uint4 d;
          fp8x4_to_bf16(rw[2 * i], d.x, d.y);
          fp8x4_to_bf16(rw[2 * i + 1], d.z, d.w);
          *reinterpret_cast<uint4*>(dst + kKvLora + 32 * hf + 8 * i) = d;
        }
      } else {
#pragma unroll
        for (int i = 0; i < 36; ++i) reinterpret_cast<uint4*>(dst)[36 * hf + i] = make_uint4(0, 0, 0, 0);
      }
    } else {
      for (int i = threadIdx.x; i < kBlk * (kLat / 8); i += 128) {
        const int key = i / (kLat / 8), part = i % (kLat / 8);
        const uint32_t k = key_s[key];
        uint16_t* dst = ks + key * kRowS + part * 8;
        if (k != kNoKey) cp_async16(dst, entry(k) + part * 16);
        else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
      }
      cp_async_wait_all();
    }
    __syncthreads();
    // from here on k_attn's block
    float s[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll 4
    for (int kk = 0; kk < kLat / 16; ++kk) {
      uint32_t af[4], bf[4];
      ldsm_x4(af, qs + (lane & 15) * kRowS + kk * 16 + (lane >> 4) * 8);
      ldsm_x4(bf, ks + (warp * 16 + (lane & 7) + ((lane >> 4) << 3)) * kRowS + kk * 16 + ((lane >> 3) & 1) * 8);
      mma_bf16(s[0], af[0], af[1], af[2], af[3], bf[0], bf[1]);
      mma_bf16(s[1], af[0], af[1], af[2], af[3], bf[2], bf[3]);
    }
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int key = warp * 16 + nt * 8 + 2 * t + (j & 1);
        s[nt][j] = key_s[key] != kNoKey ? __fmul_rn(s[nt][j], kSoftmaxScale) : -INFINITY;
        if (j < 2) mx0 = fmaxf(mx0, s[nt][j]);
        else mx1 = fmaxf(mx1, s[nt][j]);
      }
#pragma unroll
    for (int o2 = 1; o2 < 4; o2 <<= 1) {
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o2));
    }
    if (t == 0) red[warp * kHeads + g] = mx0, red[warp * kHeads + g + 8] = mx1;
    __syncthreads();
    float mn0 = m0, mn1 = m1;
#pragma unroll
    for (int w = 0; w < 4; ++w) mn0 = fmaxf(mn0, red[w * kHeads + g]), mn1 = fmaxf(mn1, red[w * kHeads + g + 8]);
    float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const float p0 = expf(__fsub_rn(s[nt][0], mn0)), p1 = expf(__fsub_rn(s[nt][1], mn0));
      const float p2 = expf(__fsub_rn(s[nt][2], mn1)), p3 = expf(__fsub_rn(s[nt][3], mn1));
      sum0 = __fadd_rn(__fadd_rn(sum0, p0), p1);
      sum1 = __fadd_rn(__fadd_rn(sum1, p2), p3);
      const int col = warp * 16 + nt * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(ps + g * kPS + col) = pack_bf16(p0, p1);
      *reinterpret_cast<uint32_t*>(ps + (g + 8) * kPS + col) = pack_bf16(p2, p3);
    }
#pragma unroll
    for (int o2 = 1; o2 < 4; o2 <<= 1) {
      sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, o2));
      sum1 = __fadd_rn(sum1, __shfl_xor_sync(0xffffffffu, sum1, o2));
    }
    if (t == 0) red[(4 + warp) * kHeads + g] = sum0, red[(4 + warp) * kHeads + g + 8] = sum1;
    __syncthreads();
    const float al0 = expf(__fsub_rn(m0, mn0)), al1 = expf(__fsub_rn(m1, mn1));
    float bs0 = 0.f, bs1 = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      bs0 = __fadd_rn(bs0, red[(4 + w) * kHeads + g]);
      bs1 = __fadd_rn(bs1, red[(4 + w) * kHeads + g + 8]);
    }
    l0 = __fadd_rn(__fmul_rn(l0, al0), bs0);
    l1 = __fadd_rn(__fmul_rn(l1, al1), bs1);
    m0 = mn0, m1 = mn1;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      o[i][0] = __fmul_rn(o[i][0], al0), o[i][1] = __fmul_rn(o[i][1], al0);
      o[i][2] = __fmul_rn(o[i][2], al1), o[i][3] = __fmul_rn(o[i][3], al1);
    }
#pragma unroll
    for (int kk = 0; kk < kBlk / 16; ++kk) {
      uint32_t af[4];
      ldsm_x4(af, ps + (lane & 15) * kPS + kk * 16 + (lane >> 4) * 8);
#pragma unroll
      for (int np = 0; np < 8; ++np) {
        uint32_t bf[4];
        ldsm_x4_t(bf, ks + (kk * 16 + (lane & 15)) * kRowS + warp * 128 + np * 16 + (lane >> 4) * 8);
        mma_bf16(o[2 * np], af[0], af[1], af[2], af[3], bf[0], bf[1]);
        mma_bf16(o[2 * np + 1], af[0], af[1], af[2], af[3], bf[2], bf[3]);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int d = warp * 128 + i * 8 + 2 * t;
    *reinterpret_cast<float2*>(a.po + (base + g) * kKvLora + d) = make_float2(o[i][0], o[i][1]);
    *reinterpret_cast<float2*>(a.po + (base + g + 8) * kKvLora + d) = make_float2(o[i][2], o[i][3]);
  }
  if (warp == 0 && t == 0) {
    *reinterpret_cast<float2*>(a.pml + (base + g) * 2) = make_float2(m0, l0);
    *reinterpret_cast<float2*>(a.pml + (base + g + 8) * 2) = make_float2(m1, l1);
  }
}

// one CTA a (row group, head): the splits merged in split order -> the mean (bf16) and (max, sum)
__global__ void __launch_bounds__(128) k_shard_combine(const float* po, const float* pml, int splits, int groups, int rows, uint16_t* v, float* ml) {
  pdl_trigger();
  pdl_wait();
  const int rg = blockIdx.x, h = blockIdx.y, d = threadIdx.x * 4;
  const size_t base = (size_t)rg * splits * kHeads + h, out = ((size_t)(rg % groups) * rows + rg / groups) * kHeads + h;
  float m = -1e30f, l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int s = 0; s < splits; ++s) m = fmaxf(m, pml[(base + (size_t)s * kHeads) * 2]);
  for (int s = 0; s < splits; ++s) {
    const float2 x = *reinterpret_cast<const float2*>(pml + (base + (size_t)s * kHeads) * 2);
    if (x.y == 0.f) continue;
    const float f = expf(__fsub_rn(x.x, m));
    l = __fadd_rn(l, __fmul_rn(x.y, f));
    const float4 w = *reinterpret_cast<const float4*>(po + (base + (size_t)s * kHeads) * kKvLora + d);
    acc[0] = __fadd_rn(acc[0], __fmul_rn(w.x, f)), acc[1] = __fadd_rn(acc[1], __fmul_rn(w.y, f));
    acc[2] = __fadd_rn(acc[2], __fmul_rn(w.z, f)), acc[3] = __fadd_rn(acc[3], __fmul_rn(w.w, f));
  }
  const float n = l == 0.f ? 1.f : l;
  *reinterpret_cast<uint2*>(v + out * kKvLora + d) = make_uint2(pack_bf16(__fdiv_rn(acc[0], n), __fdiv_rn(acc[1], n)),
                                                                pack_bf16(__fdiv_rn(acc[2], n), __fdiv_rn(acc[3], n)));
  if (threadIdx.x == 0) *reinterpret_cast<float2*>(ml + out * 2) = make_float2(m, l);
}

// one CTA a (row, head): the four ranks' means weighted by their share of the softmax, in rank order
__global__ void __launch_bounds__(128) k_shard_merge(const uint16_t* v, const float* ml, int rows, uint16_t* out) {
  pdl_trigger();
  pdl_wait();
  const size_t i = (size_t)blockIdx.x * kHeads + blockIdx.y, src = (size_t)rows * kHeads;
  const int d = threadIdx.x * 4;
  float m = -1e30f, l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
  float2 x[kTP];
#pragma unroll
  for (int k = 0; k < kTP; ++k) x[k] = *reinterpret_cast<const float2*>(ml + (k * src + i) * 2), m = fmaxf(m, x[k].x);
#pragma unroll
  for (int k = 0; k < kTP; ++k) {
    const float f = __fmul_rn(x[k].y, expf(__fsub_rn(x[k].x, m)));
    l = __fadd_rn(l, f);
    const uint2 w = *reinterpret_cast<const uint2*>(v + (k * src + i) * kKvLora + d);
    acc[0] = __fmaf_rn(f, bf2f(w.x), acc[0]), acc[1] = __fmaf_rn(f, bf2f_hi(w.x), acc[1]);
    acc[2] = __fmaf_rn(f, bf2f(w.y), acc[2]), acc[3] = __fmaf_rn(f, bf2f_hi(w.y), acc[3]);
  }
  *reinterpret_cast<uint2*>(out + i * kKvLora + d) = make_uint2(pack_bf16(__fdiv_rn(acc[0], l), __fdiv_rn(acc[1], l)),
                                                              pack_bf16(__fdiv_rn(acc[2], l), __fdiv_rn(acc[3], l)));
}

__global__ void __launch_bounds__(32) k_shard_write_key(const uint16_t* src, const int* pos, const int* slot, int rank, IdxCache c) {
  pdl_trigger();
  pdl_wait();
  const int r = blockIdx.x, p = pos[r];
  if ((p & 3) != rank) return;
  const size_t e = (size_t)(slot ? slot[r] : 0) * c.slot_stride + (p >> 2);
  reinterpret_cast<uint2*>(c.k)[e * (kIdxDim / 4) + threadIdx.x] = reinterpret_cast<const uint2*>(src)[(size_t)r * (kIdxDim / 4) + threadIdx.x];
}
}  // namespace

void shard_write_key(const uint16_t* src, const int* pos, const int* slot, int rows, int rank, IdxCache c, cudaStream_t s, bool pdl) {
  if (c.fp8) die("shard_write_key: BF16 keys only");
  launch(k_shard_write_key, dim3(rows), dim3(32), 0, s, pdl, src, pos, slot, rank, c);
}
void shard_write(const uint16_t* src, const int* pos, const int* slot, int rows, int rank, bool q4, ShardCache c,
                 cudaStream_t s, bool pdl) {
  launch(k_shard_write, dim3(rows), dim3(32), 0, s, pdl, src, pos, slot, rank, q4, c);
}
void shard_keys(const int* topk, const int* pos, int rows, int rank, bool window, uint32_t* keys, int* n, cudaStream_t s,
                bool pdl) {
  launch(k_shard_keys, dim3(rows), dim3(256), 0, s, pdl, topk, pos, rank, window, keys, n);
}
void shard_attn(const uint16_t* q_lat, const uint16_t* q, const int* pos, const int* slot, const uint32_t* rope, bool q4,
                ShardCache a, ShardCache window, const uint32_t* keys, const int* n, int rows, ShardScratch sc, uint16_t* v,
                float* ml, cudaStream_t s, bool pdl, const int* rr) {
  static bool once = [] {
    CUDA_CHECK(cudaFuncSetAttribute(k_shard<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmem));
    CUDA_CHECK(cudaFuncSetAttribute(k_shard<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmem));
    return true;
  }();
  (void)once;
  if (sc.splits < 1 || !sc.o || !sc.ml) die("shard_attn: %d splits", sc.splits);
  const ShardArgs g{q_lat, q, pos, slot, rope, rr ? rr : pos, a, window, keys, n, sc.splits, sc.own_heads ? 1 : kTP, sc.o, sc.ml};
  launch(q4 ? k_shard<true> : k_shard<false>, dim3(sc.splits, rows * g.groups), dim3(128), kSmem, s, pdl, g);
  launch(k_shard_combine, dim3(rows * g.groups, kHeads), dim3(kKvLora / 4), 0, s, pdl, (const float*)sc.o, (const float*)sc.ml,
         sc.splits, g.groups, rows, v, ml);
}
void shard_merge(const uint16_t* v, const float* ml, int rows, uint16_t* out, cudaStream_t s, bool pdl) {
  launch(k_shard_merge, dim3(rows, kHeads), dim3(kKvLora / 4), 0, s, pdl, v, ml, rows, out);
}
}  // namespace glm
