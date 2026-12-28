// The split-cache attention on four emulated ranks against an f64 host reference over the same (decoded) entries.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include "attn/shard_attn.h"
#include "experts/formats.cuh"
#include "testutil.h"
using namespace glm;
using tu::Dev;
static int g_pass, g_fail;
static void T(bool ok, const std::string& w, double a, double b) {
  ok ? ++g_pass : ++g_fail;
  printf("%s %s: %.3g (limit %.3g)\n", ok ? "ok  " : "FAIL", w.c_str(), a, b);
}
static std::vector<float> decode(const uint8_t* e, bool q4) {
  std::vector<float> v(kLat);
  for (int i = 0; i < kLat; ++i)
    v[i] = !q4 ? gx::bf16_bits_to_f(((const uint16_t*)e)[i])
           : i >= kKvLora ? gx::e4m3_to_f(e[256 + i - kKvLora])
                          : gx::e2m1_to_f(e[i / 2] >> (4 * (i & 1)) & 15) * gx::e4m3_to_f(e[320 + 8 * (i / 16 % 4) + i / 64]);
  return v;
}
int main() {
  std::mt19937_64 rng(3);
  std::normal_distribution<float> nd;
  const int S = 9000, slots = 2, cap = S / 4 + 8, ring = 64;
  const std::vector<int> pos = {8999, 8998, 2047, 2048, 100, 0, 7777, 8191};
  const int R = pos.size();
  std::vector<int> slot(R);
  for (int r = 0; r < R; ++r) slot[r] = r == 6;
  // entries of both banks: latents near an RMS-normed vector, every 7th block small
  std::vector<uint16_t> ent[2];
  for (auto& e : ent) {
    e.resize((size_t)slots * S * kLat);
    for (size_t i = 0; i < e.size(); ++i) e[i] = gx::f_to_bf16_bits(nd(rng) * (i / 16 % 7 == 3 ? 0.02f : 1.f));
  }
  std::vector<int> tk((size_t)R * kTopK, -1);
  for (int r = 0; r < R; ++r)
    if (pos[r] >= kTopK) {
      std::vector<int> a(pos[r] + 1);
      for (int i = 0; i <= pos[r]; ++i) a[i] = i;
      if (r == 1) std::stable_partition(a.begin(), a.end(), [](int x) { return x % 4 == 2; });  // one rank holds nearly all
      else std::shuffle(a.begin(), a.end(), rng);
      std::sort(a.begin(), a.begin() + kTopK);
      std::copy(a.begin(), a.begin() + kTopK, tk.begin() + (size_t)r * kTopK);
    }
  std::vector<uint16_t> ql((size_t)R * 64 * kKvLora), q((size_t)R * 64 * kRope);
  for (size_t i = 0; i < ql.size(); ++i) ql[i] = gx::f_to_bf16_bits(nd(rng) * (i / kKvLora % 3 ? 1.2f : 4.f));  // flat and peaked heads
  for (auto& x : q) x = gx::f_to_bf16_bits(nd(rng));
  std::vector<uint32_t> rope((size_t)S * 32);
  for (auto& x : rope) { const float a = nd(rng); x = gx::f_to_bf16_bits(cosf(a)) | (uint32_t)gx::f_to_bf16_bits(sinf(a)) << 16; }
  Dev<uint16_t> dql(ql), dq(q);
  Dev<uint32_t> drope(rope);
  Dev<int> dpos(pos), dslot(slot), dtk(tk);
  for (bool q4 : {false, true})
    for (bool win : {false, true}) {
      const size_t eb = entry_bytes(q4);
      std::vector<std::vector<uint8_t>> hc[2] = {std::vector<std::vector<uint8_t>>(4), std::vector<std::vector<uint8_t>>(4)};
      Dev<uint8_t> dc[2][4];
      for (int b = 0; b < 2; ++b)
        for (int k = 0; k < 4; ++k) {
          const int cp = b ? S / 4 + 8 : cap;
          dc[b][k] = Dev<uint8_t>((size_t)slots * cp * eb);
          for (int sl = 0; sl < slots; ++sl) {
            std::vector<uint16_t> src(ent[b].begin() + (size_t)sl * S * kLat, ent[b].begin() + (size_t)(sl + 1) * S * kLat);
            std::vector<int> pp(S), ss(S, sl);
            for (int i = 0; i < S; ++i) pp[i] = i;
            Dev<uint16_t> a(src); Dev<int> p(pp), s(ss);
            shard_write(a.p, p.p, s.p, S, k, q4, ShardCache{dc[b][k].p, (size_t)cp, 0}, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
          }
          hc[b][k] = dc[b][k].down();
        }
      if (win) for (int k = 0; k < 4; ++k) {  // the encoder's error on bank A
        double se = 0, sx = 0;
        for (int i = 0; i < 500; ++i) {
          const auto v = decode(&hc[0][k][(size_t)i * eb], q4);
          for (int j = 0; j < kLat; ++j) { const double x = gx::bf16_bits_to_f(ent[0][(size_t)(4 * i + k) * kLat + j]); se += (v[j] - x) * (v[j] - x), sx += x * x; }
        }
        if (!k || se / sx > 0.02) T(sqrt(se / sx) <= (q4 ? 0.13 : 0), std::string(q4 ? "NVFP4" : "BF16") + " entry: relative error", sqrt(se / sx), q4 ? 0.13 : 0);
      }
      const size_t vq = (size_t)R * 16 * kKvLora;
      std::vector<uint16_t> gv[4];
      std::vector<float> gm[4];
      int nmax = 0;
      for (int k = 0; k < 4; ++k) {
        Dev<uint32_t> keys((size_t)R * kShardMaxKeys);
        Dev<int> n(R);
        const int sp = 8;
        Dev<float> so((size_t)R * 4 * sp * 16 * kKvLora), sm((size_t)R * 4 * sp * 32), ml((size_t)R * 128);
        Dev<uint16_t> v((size_t)R * 64 * kKvLora);
        shard_keys(dtk.p, dpos.p, R, k, win, keys.p, n.p, 0);
        shard_attn(dql.p, dq.p, dpos.p, dslot.p, drope.p, q4, ShardCache{dc[0][k].p, (size_t)cap, 0}, ShardCache{dc[1][k].p, (size_t)cap, 0},
                   keys.p, n.p, R, ShardScratch{so.p, sm.p, sp}, v.p, ml.p, 0);
        gv[k] = v.down(), gm[k] = ml.down();
        for (int x : n.down()) nmax = std::max(nmax, x);
      }
      std::vector<double> ref((size_t)R * 64 * kKvLora);
#pragma omp parallel for collapse(2) schedule(dynamic)
      for (int r = 0; r < R; ++r)
        for (int hd = 0; hd < 64; ++hd) {
          std::vector<std::pair<int, int>> ks;
          for (int i = 0; i < kTopK; ++i) { const int p = pos[r] < kTopK ? (i <= pos[r] ? i : -1) : tk[(size_t)r * kTopK + i]; if (p >= 0) ks.push_back({0, p}); }
          if (win) for (int p = std::max(0, pos[r] - 127); p <= pos[r]; ++p) ks.push_back({1, p});
          double qv[kLat];
          for (int i = 0; i < kKvLora; ++i) qv[i] = gx::bf16_bits_to_f(ql[((size_t)r * 64 + hd) * kKvLora + i]);
          for (int i = 0; i < 32; ++i) {
            const float x0 = gx::bf16_bits_to_f(q[((size_t)r * 64 + hd) * kRope + 2 * i]), x1 = gx::bf16_bits_to_f(q[((size_t)r * 64 + hd) * kRope + 2 * i + 1]);
            const uint32_t cs = rope[(size_t)pos[r] * 32 + i];
            const float c = gx::bf16_bits_to_f(cs & 0xFFFF), s = gx::bf16_bits_to_f(cs >> 16);
            qv[kKvLora + i] = gx::bf16r(gx::bf16r(x0 * c) - gx::bf16r(x1 * s)), qv[kKvLora + 32 + i] = gx::bf16r(gx::bf16r(x1 * c) + gx::bf16r(x0 * s));
          }
          std::vector<std::vector<float>> es;
          std::vector<double> sc;
          double m = -1e300, l = 0;
          for (auto [b, p] : ks) {
            es.push_back(decode(&hc[b][p & 3][((size_t)slot[r] * cap + p / 4) * eb], q4));
            double s = 0;
            for (int i = 0; i < kLat; ++i) s += qv[i] * es.back()[i];
            sc.push_back(s / 16), m = std::max(m, sc.back());
          }
          double* o = &ref[((size_t)r * 64 + hd) * kKvLora];
          for (size_t i = 0; i < ks.size(); ++i) { const double w = exp(sc[i] - m); l += w; for (int j = 0; j < kKvLora; ++j) o[j] += w * es[i][j]; }
          for (int j = 0; j < kKvLora; ++j) o[j] /= l;
        }
      double worst = 0, sum = 0;
      for (int dst = 0; dst < 4; ++dst) {
        std::vector<uint16_t> v(4 * vq);
        std::vector<float> ml((size_t)4 * R * 32);
        for (int k = 0; k < 4; ++k)  // the all-to-all
          for (int r = 0; r < R; ++r) {
            std::copy_n(&gv[k][((size_t)dst * R + r) * 16 * kKvLora], 16 * kKvLora, &v[k * vq + (size_t)r * 16 * kKvLora]);
            std::copy_n(&gm[k][((size_t)dst * R + r) * 32], 32, &ml[((size_t)k * R + r) * 32]);
          }
        Dev<uint16_t> dv(v), out(vq); Dev<float> dm(ml);
        shard_merge(dv.p, dm.p, R, out.p, 0);
        const auto h = out.down();
        for (int r = 0; r < R; ++r)
          for (int hd = 0; hd < 16; ++hd) {
            double e = 0, x = 0;
            for (int j = 0; j < kKvLora; ++j) {
              const double a = ref[((size_t)r * 64 + dst * 16 + hd) * kKvLora + j], b = gx::bf16_bits_to_f(h[((size_t)r * 16 + hd) * kKvLora + j]);
              e += (a - b) * (a - b), x += a * a;
            }
            worst = std::max(worst, sqrt(e / x)), sum += sqrt(e / x);
          }
      }
      const std::string nm = std::string(q4 ? "NVFP4" : "BF16") + (win ? " cache + window" : " cache");
      T(worst < 0.012, nm + ", worst head vs f64", worst, 0.012);
      T(sum / (R * 64) < 0.005, nm + ", mean head vs f64", sum / (R * 64), 0.005);
      printf("     most keys on one rank: %d\n", nmax);
    }
  printf("%d passed, %d failed\n", g_pass, g_fail);
  return g_fail != 0;
}
