// The split-cache attention on the four ranks (docs/split-attention.md): its result against the replicated-cache
// sparse_attn, then microseconds a layer pass inside a captured graph: the local attention, the split one (queries
// gathered, partials exchanged, merged) for BF16 and NVFP4 entries, and its two collectives alone.
//   split_bench [--fleet FILE] [--rank r] [--local]     (--local: one box, a loop-back proxy, no network, no check)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>
#include "attn/shard_attn.h"
#include "experts/formats.cuh"
#include "comm/collectives.h"
#include "comm/glmcoll.h"
#include "comm/ring.h"
#include "common/check.h"
using namespace glm;
static float bf(uint16_t b) { const uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }
static uint16_t tobf(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16); }
template <class T> static T* dev(size_t n) { T* p; CUDA_CHECK(cudaMalloc(&p, n * sizeof(T))); CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T))); return p; }
template <class T> static T* dev(const std::vector<T>& v) { T* p = dev<T>(v.size()); CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }

int main(int argc, char** argv) {
  comm::Options o;
  o.bootstrap_timeout_s = 60;
  bool local = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--rank" && i + 1 < argc) o.rank = atoi(argv[++i]);
    else if (a == "--fleet" && i + 1 < argc) o.fleet = argv[++i];
    else if (a == "--local") local = true, o.mode = comm::Options::kLoopProxy;
  }
  comm::Ring ring(o);
  const auto& ch = ring.dev();
  const int rank = ring.rank(), P = 1 << 17, sets = 8, kMaxR = 4, passes = 106;
  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  std::mt19937_64 rng(11);  // the same on every rank
  std::normal_distribution<float> nd;
  std::vector<uint16_t> pool(1 << 20);
  for (auto& x : pool) x = tobf(nd(rng));
  uint16_t* full = dev<uint16_t>((size_t)P * kLat);
  uint16_t* fullq = dev<uint16_t>((size_t)P * kLat);  // the NVFP4 entries decoded: what the split cache holds
  uint8_t* sh[2] = {dev<uint8_t>((size_t)P / 4 * kEntryBf16), dev<uint8_t>((size_t)P / 4 * kEntryNvfp4)};
  {
    const int B = 8192;
    std::vector<uint16_t> h((size_t)B * kLat);
    std::vector<int> pp(B);
    int* dp = dev<int>(B);
    uint8_t* tmp = dev<uint8_t>((size_t)P / 4 * kEntryNvfp4);
    std::vector<uint8_t> e((size_t)B / 4 * kEntryNvfp4);
    for (int b = 0; b < P; b += B) {
      for (int i = 0; i < B; ++i) {
        pp[i] = b + i;
        std::copy_n(&pool[(size_t)(b + i) * 7919 % (pool.size() - kLat)], kLat, &h[(size_t)i * kLat]);
      }
      CUDA_CHECK(cudaMemcpy(full + (size_t)b * kLat, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dp, pp.data(), B * 4, cudaMemcpyHostToDevice));
      for (int q4 = 0; q4 < 2; ++q4) shard_write(full + (size_t)b * kLat, dp, nullptr, B, rank, q4, ShardCache{sh[q4], 0, 0}, st);
      for (int k = 0; k < 4; ++k) {  // every rank's entries, as this rank would write them
        shard_write(full + (size_t)b * kLat, dp, nullptr, B, k, true, ShardCache{tmp, 0, 0}, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaMemcpy(e.data(), tmp + (size_t)b / 4 * kEntryNvfp4, e.size(), cudaMemcpyDeviceToHost));
        for (int i = 0; i < B / 4; ++i) {
          const uint8_t* x = &e[(size_t)i * kEntryNvfp4];
          uint16_t* y = &h[((size_t)4 * i + k) * kLat];
          for (int j = 0; j < kLat; ++j)
            y[j] = tobf(j >= kKvLora ? gx::e4m3_to_f(x[256 + j - kKvLora])
                                     : gx::e2m1_to_f(x[j / 2] >> (4 * (j & 1)) & 15) * gx::e4m3_to_f(x[320 + 8 * (j / 16 % 4) + j / 64]));
        }
      }
      CUDA_CHECK(cudaMemcpy(fullq + (size_t)b * kLat, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
    }
  }
  std::vector<int> pos(kMaxR), tk;
  for (int r = 0; r < kMaxR; ++r) pos[r] = P - 1 - r;
  for (int s = 0; s < sets * kMaxR; ++s) {
    std::vector<int> a(2 * kTopK);
    for (auto& x : a) x = rng() % (P - 8);
    std::sort(a.begin(), a.end());
    a.erase(std::unique(a.begin(), a.end()), a.end());
    std::shuffle(a.begin(), a.end(), rng);
    std::sort(a.begin(), a.begin() + kTopK);
    tk.insert(tk.end(), a.begin(), a.begin() + kTopK);
  }
  int *dpos = dev(pos), *dtk = dev(tk);
  std::vector<uint16_t> hql((size_t)kMaxR * 64 * kKvLora), hq((size_t)kMaxR * 64 * kQkDim);
  for (auto& x : hql) x = tobf(1.2f * nd(rng));
  for (auto& x : hq) x = tobf(nd(rng));
  std::vector<uint16_t> ml_(0), mql, mq, mqr;  // this rank's heads
  for (int r = 0; r < kMaxR; ++r)
    for (int h = 0; h < 16; ++h) {
      const size_t i = (size_t)r * 64 + rank * 16 + h;
      mql.insert(mql.end(), &hql[i * kKvLora], &hql[i * kKvLora] + kKvLora);
      mq.insert(mq.end(), &hq[i * kQkDim], &hq[i * kQkDim] + kQkDim);
      mqr.insert(mqr.end(), &hq[i * kQkDim] + kNope, &hq[i * kQkDim] + kQkDim);
    }
  uint16_t *dql = dev(mql), *dq = dev(mq), *dqr = dev(mqr);
  std::vector<uint32_t> hrope((size_t)P * 32);
  for (auto& x : hrope) { const float a = nd(rng); x = tobf(cosf(a)) | (uint32_t)tobf(sinf(a)) << 16; }
  uint32_t* rope = dev(hrope);
  uint32_t* keys = dev<uint32_t>((size_t)2 * sets * kMaxR * kShardMaxKeys);
  int* nk = dev<int>(2 * sets * kMaxR);
  uint16_t *aql = dev<uint16_t>((size_t)kMaxR * 64 * kKvLora), *aqr = dev<uint16_t>((size_t)kMaxR * 64 * kRope);
  uint16_t *v = dev<uint16_t>((size_t)kMaxR * 64 * kKvLora), *v2 = dev<uint16_t>((size_t)kMaxR * 64 * kKvLora);
  float *ml = dev<float>((size_t)kMaxR * 128), *ml2 = dev<float>((size_t)kMaxR * 128);
  uint16_t *out = dev<uint16_t>((size_t)kMaxR * 16 * kKvLora), *ref = dev<uint16_t>((size_t)kMaxR * 16 * kKvLora);
  float *so = dev<float>((size_t)kMaxR * 4 * 16 * 16 * kKvLora), *sm = dev<float>((size_t)kMaxR * 4 * 16 * 32);
  for (int w = 0; w < 2; ++w)
    for (int s = 0; s < sets; ++s) shard_keys(dtk + (size_t)s * kMaxR * kTopK, dpos, kMaxR, rank, w, keys + (size_t)(w * sets + s) * kMaxR * kShardMaxKeys, nk + (w * sets + s) * kMaxR, st);
  CUDA_CHECK(cudaStreamSynchronize(st));

  auto lat = [&](int R, int s, bool dec = false) {
    KvCache kv; kv.kv = dec ? fullq : full;
    sparse_attn(dql, dq, dpos, nullptr, rope, kv, dtk + (size_t)s * kMaxR * kTopK, R, R <= 2 ? 16 : 8, AttnScratch{so, sm, 16}, ref, st, true);
  };
  auto gather = [&](int R) {
    const comm::glm::RowSeg g[2] = {{dql, (size_t)16 * kKvLora * 2, aql, (size_t)64 * kKvLora * 2, (size_t)16 * kKvLora * 2},
                                    {dqr, (size_t)16 * kRope * 2, aqr, (size_t)64 * kRope * 2, (size_t)16 * kRope * 2}};
    comm::glm::allgather_rows(ch, g, 2, R, st, 0, 0, true);
  };
  auto exchange = [&](int R) {
    const comm::A2aSeg a[2] = {{v, (size_t)16 * kKvLora * 2, v2, (size_t)16 * kKvLora * 2, (size_t)16 * kKvLora * 2}, {ml, 128, ml2, 128, 128}};
    comm::alltoall_rows(ch, a, 2, R, st, 8);
  };
  auto attn = [&](int R, int s, bool q4, bool w, int sp) {
    shard_attn(aql, aqr, dpos, nullptr, rope, q4, ShardCache{sh[q4], 0, 0}, ShardCache{sh[q4], 0, 0}, keys + (size_t)(w * sets + s) * kMaxR * kShardMaxKeys,
               nk + (w * sets + s) * kMaxR, R, ShardScratch{so, sm, sp}, v, ml, st, true);
  };
  int fail = 0;
  if (!local)
    for (int q4 = 0; q4 < 2; ++q4)
      for (int R : {1, kMaxR}) {
        double worst = 0;
        for (int s = 0; s < sets; ++s) {
          lat(R, s, q4); gather(R); attn(R, s, q4, false, 8); exchange(R); shard_merge(v2, ml2, R, out, st, true);
          CUDA_CHECK(cudaStreamSynchronize(st));
          std::vector<uint16_t> a((size_t)R * 16 * kKvLora), b(a.size());
          CUDA_CHECK(cudaMemcpy(a.data(), ref, a.size() * 2, cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(b.data(), out, b.size() * 2, cudaMemcpyDeviceToHost));
          for (int h = 0; h < R * 16; ++h) {
            double e = 0, x = 0;
            for (int j = 0; j < kKvLora; ++j) { const double y = bf(a[(size_t)h * kKvLora + j]), d = bf(b[(size_t)h * kKvLora + j]) - y; e += d * d, x += y * y; }
            worst = std::max(worst, sqrt(e / x));
          }
        }
        const double lim = 0.012;
        fail += !(worst < lim);
        if (!rank) printf("%s split vs replicated, %d rows, worst head %.4f (limit %.3f) %s\n", q4 ? "NVFP4" : "BF16", R, worst, lim, worst < lim ? "ok" : "FAIL");
      }
  auto bench = [&](const std::string& nm, int R, std::function<void(int)> f) {
    cudaGraph_t g; cudaGraphExec_t x;
    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < passes; ++i) f(i % sets);
    CUDA_CHECK(cudaStreamEndCapture(st, &g));
    CUDA_CHECK(cudaGraphInstantiate(&x, g, 0));
    std::vector<double> t;
    for (int i = 0; i < 60; ++i) {
      const auto t0 = std::chrono::steady_clock::now();
      CUDA_CHECK(cudaGraphLaunch(x, st));
      CUDA_CHECK(cudaStreamSynchronize(st));
      t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / passes);
    }
    std::sort(t.begin(), t.end());
    if (!rank) printf("%-34s rows %d  %7.1f us a pass (p90 %.1f), %5.2f ms a step\n", nm.c_str(), R, t[t.size() / 2], t[t.size() * 9 / 10], t[t.size() / 2] * passes / 1000);
    fflush(stdout);
    CUDA_CHECK(cudaGraphExecDestroy(x)); CUDA_CHECK(cudaGraphDestroy(g));
  };
  for (int R : {1, 2, 4}) {
    bench("replicated BF16 (no exchange)", R, [&](int s) { lat(R, s); });
    bench("split BF16", R, [&](int s) { gather(R); attn(R, s, false, false, 8); exchange(R); shard_merge(v2, ml2, R, out, st, true); });
    for (int sp : {8, 12, 16}) bench("split NVFP4, " + std::to_string(sp) + " splits", R, [&](int s) { gather(R); attn(R, s, true, false, sp); exchange(R); shard_merge(v2, ml2, R, out, st, true); });
    bench("split NVFP4 + window, 8 splits", R, [&](int s) { gather(R); attn(R, s, true, true, 8); exchange(R); shard_merge(v2, ml2, R, out, st, true); });
    bench("  its attention alone", R, [&](int s) { attn(R, s, true, false, 8); });
    bench("  its two collectives alone", R, [&](int) { gather(R); exchange(R); });
  }
  printf("rank %d: %s;\n", rank, fail ? "FAILED" : "passed");
  return fail != 0;
}
