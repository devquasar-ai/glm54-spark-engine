// The NVFP4 projections: GEMV, GEMM and dequantisation, on random tensors and (given DIRs of dump_nvfp4.py) real
// ones. References: the weights v * s decoded on the host from the canonical tensors, packed as kBF16T; NVFP4's
// f32 output must be the BF16 GEMV's times weight_scale_2 bit for bit, the GEMM the GEMV bit for bit, and the f32
// output within rounding of the host's f64 product.
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>
#include "attn/attn.h"
#include "experts/layout.h"
#include "testutil.h"
using namespace glm;
using tu::Dev;
static int g_pass = 0, g_fail = 0;
static void T(bool ok, const char* nm, const char* what, size_t bad, size_t n) {
  ok ? ++g_pass : ++g_fail;
  printf("%s %-28s %s: %zu of %zu differ\n", ok ? "ok  " : "FAIL", nm, what, bad, n);
}
struct Case { std::string nm; int N, K; float a, b; std::vector<uint8_t> w, s; int split, grp, xg; bool glu; };
static std::mt19937_64 rng(5);

static void run(const Case& c) {
  const int N = c.N, K = c.K, ldx = c.xg ? c.xg * (N / c.grp) : K;
  std::vector<uint8_t> tile(weight_bytes(WFmt::kNVFP4, N, K));
  gx::pack_nvfp4(c.w.data(), c.s.data(), N, K, tile.data());
  std::vector<float> W((size_t)N * K);
  std::vector<uint16_t> wb(W.size()), wt(W.size());
#pragma omp parallel for
  for (int n = 0; n < N; ++n)
    for (int k = 0; k < K; ++k) {
      const float v = gx::canon_q4(c.w.data(), c.s.data(), K, n, k);
      W[(size_t)n * K + k] = v;
      const uint16_t b = gx::f_to_bf16_bits(v);
      wb[(size_t)n * K + k] = b;
      wt[((((size_t)(n / 8) * (K / 64) + k / 64) * 2 + k % 16 / 8) * 32 + 4 * (n % 8) + k % 64 / 16) * 8 + k % 8] = b;
    }
  size_t inexact = 0;
  for (size_t i = 0; i < W.size(); ++i) inexact += gx::bf16_bits_to_f(wb[i]) != W[i];
  T(!inexact, c.nm.c_str(), "v * s exact in bf16", inexact, W.size());
  Dev<uint8_t> dt(tile);
  Dev<uint16_t> dw(wt), dq(W.size()), scr(W.size());
  for (bool tiled : {false, true}) {
    dequant_nvfp4(dt.p, N, K, dq.p, K, 0, false, tiled);
    const auto h = dq.down();
    size_t bad = 0;
    for (size_t i = 0; i < h.size(); ++i) bad += h[i] != (tiled ? wt : wb)[i] && ((h[i] | (tiled ? wt : wb)[i]) & 0x7FFF);
    T(!bad, c.nm.c_str(), tiled ? "dequant kBF16T" : "dequant rows", bad, h.size());
  }
  const int R = 40;
  std::normal_distribution<float> nd(0, 0.7f);
  std::vector<uint16_t> hx((size_t)R * ldx);
  for (auto& v : hx) v = gx::f_to_bf16_bits(nd(rng));
  Dev<uint16_t> x(hx);
  const int NO = c.glu ? N / 2 : N;
  auto seg = [&](WFmt f, const void* w, void* y, int ldy) {
    GemvSeg s;
    s.fmt = f, s.w = w, s.n = N, s.y = y, s.ldy = ldy, s.group_rows = c.grp, s.x_group = c.xg;
    if (f == WFmt::kNVFP4) s.s2[0] = c.a, s.s2[1] = c.b;
    return s;
  };
  for (int rows : {1, 6, 16}) {
    Dev<float> y((size_t)R * N), z((size_t)R * N);
    GemvSeg q = seg(WFmt::kNVFP4, dt.p, y.p, N), b = seg(WFmt::kBF16T, dw.p, z.p, N);
    for (int sp : {1, c.split}) {
      if (sp != 1 && sp == 1) continue;
      gemv(x.p, ldx, rows, K, &q, 1, GemvOut::kF32, sp, 0);
      gemv(x.p, ldx, rows, K, &b, 1, GemvOut::kF32, sp, 0);
      const auto hy = y.down(), hz = z.down();
      size_t bad = 0;
      for (size_t i = 0; i < (size_t)rows * N; ++i) bad += hy[i] != hz[i] * (i % N % 2 ? c.b : c.a);
      T(!bad, c.nm.c_str(), sp == 1 ? "GEMV f32 = BF16 GEMV * s2" : "GEMV f32 split-K = BF16 GEMV * s2", bad, (size_t)rows * N);
      if (rows == 6 && sp == 1) {
        double worst = 0;
        bad = 0;
#pragma omp parallel for reduction(+ : bad) reduction(max : worst)
        for (int n = 0; n < N; ++n)
          for (int r = 0; r < rows; ++r) {
            double s = 0, a = 0;
            const uint16_t* xr = hx.data() + (size_t)r * ldx + (c.grp ? n / c.grp * c.xg : 0);
            for (int k = 0; k < K; ++k) { const double p = (double)W[(size_t)n * K + k] * gx::bf16_bits_to_f(xr[k]); s += p, a += std::fabs(p); }
            const double m = n % 2 ? c.b : c.a, e = std::fabs(hy[(size_t)r * N + n] - s * m) / (a * m + 1e-30);
            worst = std::max(worst, e);
            bad += e > 2e-6;
          }
        printf("     worst error / sum|w x| %.2e\n", worst);
        T(!bad, c.nm.c_str(), "GEMV f32 = f64 product", bad, (size_t)rows * N);
      }
    }
  }
  const GemvOut out = c.glu ? GemvOut::kSwiGLU : GemvOut::kBF16;
  Dev<uint16_t> yv((size_t)R * NO), ym((size_t)R * NO);
  for (int sp : {1, c.split}) {
    for (int r0 = 0; r0 < R; r0 += 16) {
      GemvSeg q = seg(WFmt::kNVFP4, dt.p, yv.p + (size_t)r0 * NO, NO);
      gemv(x.p + (size_t)r0 * ldx, ldx, std::min(16, R - r0), K, &q, 1, out, sp, 0);
    }
    GemvSeg q = seg(WFmt::kNVFP4, dt.p, ym.p, NO);
    gemm(x.p, ldx, R, K, &q, 1, out, sp, 0, false, scr.p, scr.n);
    const auto a = yv.down(), b = ym.down();
    size_t bad = 0;
    for (size_t i = 0; i < a.size(); ++i) bad += a[i] != b[i];
    T(!bad, c.nm.c_str(), c.glu ? "SwiGLU GEMM = GEMV" : "bf16 GEMM = GEMV", bad, a.size());
  }
}
int main(int argc, char** argv) {
  std::uniform_int_distribution<int> by(0, 255), sc(24, 110);
  auto rnd = [&](const char* nm, int N, int K, int split, int grp, int xg, bool glu) {
    Case c{nm, N, K, 3.7e-3f, glu ? 1.9e-3f : 3.7e-3f, {}, {}, split, grp, xg, glu};
    c.w.resize((size_t)N * K / 2), c.s.resize((size_t)N * K / 16);
    for (auto& v : c.w) v = by(rng);
    for (auto& v : c.s) v = sc(rng);
    run(c);
  };
  rnd("random x-projection", 656, 6144, 4, 0, 0, false);
  rnd("random W_UV", 4096, 512, 1, 256, 512, false);
  rnd("random gate/up", 1024, 6144, 4, 0, 0, true);
  for (int i = 1; i < argc; ++i)
    for (const char* nm : {"q_a", "kv_a", "q_b", "w_uv", "o", "gate_up", "down"}) {
      const std::string p = std::string(argv[i]) + "/" + nm;
      Case c;
      std::ifstream(p + ".txt") >> c.N >> c.K >> c.a >> c.b;
      c.nm = std::string("real ") + nm, c.w.resize((size_t)c.N * c.K / 2), c.s.resize((size_t)c.N * c.K / 16);
      std::ifstream fw(p + ".w", std::ios::binary), fs(p + ".s", std::ios::binary);
      if (!fw.read((char*)c.w.data(), c.w.size()) || !fs.read((char*)c.s.data(), c.s.size())) { printf("cannot read %s\n", p.c_str()); return 1; }
      const bool uv = c.nm == "real w_uv";
      c.glu = c.nm == "real gate_up", c.split = c.K == 6144 ? 4 : 1, c.grp = uv ? 256 : 0, c.xg = uv ? 512 : 0;
      run(c);
    }
  printf("%d passed, %d failed\n", g_pass, g_fail);
  return g_fail != 0;
}
