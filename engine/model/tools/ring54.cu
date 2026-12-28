// GLM-5.4 on the four Sparks, one load (every rank with the same arguments; rank 0 prints):
//   ring54 [--fleet FILE] [--rank r] --weights PATH (%d: the rank) | --synthetic   [--local: one box, loop-back, no network]
//          [--max-ctx N] [--drafts K] mode...
//   ref TOKENS.i32 REFDIR   the prompt in eager 16-row steps against ref54.py (hidden rows, logits)
//   gen TOKENS.i32 N OUT    N greedy tokens after the prompt, without drafts, then with 1 .. K; the ids into OUT
//   pp CTX M,M..            prompt processing: M positions from CTX on (over a filled cache), tok/s
//   bench CTX R,R..         step times over a filled cache of CTX positions, and where one step's time goes
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>
#include <cuda_profiler_api.h>
#include "comm/ring.h"
#include "common/check.h"
#include "model/model.h"
#include "weights/loader.h"
using namespace glm::model;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
template <class T> static std::vector<T> file(const std::string& p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f) die("ring54: %s", p.c_str());
  std::vector<T> v((size_t)f.tellg() / sizeof(T));
  f.seekg(0), f.read((char*)v.data(), v.size() * sizeof(T));
  return v;
}
static double avail_gib() {
  std::ifstream f("/proc/meminfo");
  std::string k; double v;
  while (f >> k >> v) { if (k == "MemAvailable:") return v / 1048576; std::getline(f, k); }
  return 0;
}
struct RefSink : Sink {
  std::vector<float> rh, lr;
  std::vector<int32_t> top;
  std::vector<int> row_at;  // position -> saved row, -1
  int saved = 0, same = 0, n = 0, nk = 0;
  double kl = 0;
  std::vector<double> mean, worst;
  void tensor(int i, const char* name, const int32_t* pos, int R, const void* data, size_t) override {
    if (std::strcmp(name, "hidden") || i < 0 || i >= kPasses) return;
    const uint16_t* x = static_cast<const uint16_t*>(data);
    for (int r = 0; r < R; ++r) {
      const int k = row_at[pos[r]];
      if (k < 0) continue;
      const float* y = &rh[((size_t)i * saved + k) * kDim];
      double e = 0, s = 0;
      for (int j = 0; j < kDim; ++j) {
        const uint32_t b = (uint32_t)x[(size_t)r * kDim + j] << 16;
        float v; std::memcpy(&v, &b, 4);
        e += (double)(v - y[j]) * (v - y[j]), s += (double)y[j] * y[j];
      }
      e = std::sqrt(e / s), mean[i] += e / saved, worst[i] = std::max(worst[i], e);
    }
  }
  void logits(const int32_t* pos, int R, const float* full, bool mtp) override {
    if (mtp) return;
    for (int r = 0; r < R; ++r) {
      const float* x = full + (size_t)r * kVocab;
      ++n, same += (int)(std::max_element(x, x + kVocab) - x) == top[pos[r]];
      if (row_at[pos[r]] < 0) continue;
      const float* y = &lr[(size_t)row_at[pos[r]] * kVocab];
      auto lse = [](const float* z) { const double m = *std::max_element(z, z + kVocab); double t = 0; for (int j = 0; j < kVocab; ++j) t += std::exp(z[j] - m); return m + std::log(t); };
      const double lx = lse(x), ly = lse(y);
      ++nk;
      for (int j = 0; j < kVocab; ++j) kl += std::exp(y[j] - ly) * ((y[j] - ly) - (x[j] - lx));
    }
  }
};

int main(int argc, char** argv) {
  comm::Options co;
  co.cap = 4 << 20, co.bootstrap_timeout_s = 120;
  Options mo;
  std::string weights;
  bool synth = false;
  int a = 1, fails = 0;
  for (; a < argc && argv[a][0] == '-'; ++a) {
    const std::string s = argv[a];
    if (s == "--synthetic") synth = true;
    else if (s == "--local") co.mode = comm::Options::kLoopProxy;
    else if (a + 1 >= argc) die("ring54: %s", s.c_str());
    else if (s == "--fleet") co.fleet = argv[++a];
    else if (s == "--rank") co.rank = atoi(argv[++a]);
    else if (s == "--weights") weights = argv[++a];
    else if (s == "--max-ctx") mo.max_ctx = atoi(argv[++a]);
    else if (s == "--drafts") mo.drafts = atoi(argv[++a]);
    else if (s == "--chunk") mo.prefill_rows = atoi(argv[++a]);
    else if (s == "--pieces") mo.prefill_pieces = atoi(argv[++a]);
    else die("ring54: unknown option %s", s.c_str());
  }
  comm::Ring ring(co);
  const int rk = ring.rank();
  auto mem = [&](const char* when) {
    double m = avail_gib(), all[4] = {m, m, m, m};
    if (co.mode == comm::Options::kRing) ring.allgather_host(&m, all, 8);
    if (!rk) std::printf("available memory %s: %.1f %.1f %.1f %.1f GiB\n", when, all[0], all[1], all[2], all[3]), std::fflush(stdout);
    if (*std::min_element(all, all + 4) < 5) die("ring54: under 5 GiB available on a rank %s", when);
  };
  mem("before the load");
  const double t0 = now();
  Model m(rk, mo);
  std::unique_ptr<glw::WeightFile> wf;
  if (synth) m.bind_synthetic(SynthOptions{}, ring);
  else {
    char p[1024];
    std::snprintf(p, sizeof p, weights.c_str(), rk);
    wf = std::make_unique<glw::WeightFile>(p, rk, kRanks);
    glw::LoadOptions lo;
    lo.verify_crc = true;  // the file came over the network
    wf->load(lo);
    m.bind(*wf, ring);
  }
  if (!rk) std::printf("%.1f GB of weights a rank bound in %.0f s; caches of %d positions, %.2f GB a rank\n", m.weight_bytes() / 1e9, now() - t0, mo.max_ctx, (double)m.cache_pos_bytes() * mo.max_ctx / 1e9);
  m.prefill_init();
  mem("after the load and the buffers");
  const Sampling greedy;
  auto same_everywhere = [&](const std::vector<int32_t>& t) {
    uint64_t h = 0xcbf29ce484222325ull, all[4];
    for (int32_t x : t) h = (h ^ (uint32_t)x) * 0x100000001b3ull;
    if (co.mode != comm::Options::kRing) return true;
    ring.allgather_host(&h, all, 8);
    return all[0] == all[1] && all[0] == all[2] && all[0] == all[3];
  };
  while (a < argc) {
    const std::string mode = argv[a++];
    if (mode == "ref") {
      const auto tok = file<int32_t>(argv[a++]);
      const std::string dir = argv[a++];
      const int M = (int)tok.size();
      RefSink s;
      if (!rk) {
        s.rh = file<float>(dir + "/hidden.f32"), s.lr = file<float>(dir + "/logits.f32"), s.top = file<int32_t>(dir + "/top1.i32");
        s.row_at.assign(M, -1), s.mean.assign(kPasses, 0), s.worst.assign(kPasses, 0);
        for (int i = 0; i < M; ++i) if (i < 32 || i >= M - 32) s.row_at[i] = s.saved++;
      }
      const double t = now();
      m.prefill(0, 0, M, tok.data(), nullptr, kFlagDump | kFlagLogits, &s);
      if (!rk) {
        for (int i : {0, 1, 3, 6, 19, 25, 26, 53, 54, 81, 82, 105}) std::printf("  pass %3d layer %2d: against PyTorch mean %.2f%%, worst %.2f%%\n", i, pass_of(i).layer, 100 * s.mean[i], 100 * s.worst[i]);
        const bool ok = s.same >= 0.97 * s.n && s.kl / s.nk < 0.01;
        fails += !ok;
        std::printf("%s ref: next token as PyTorch's at %d of %d positions, KL %.5f nats, %.0f s\n", ok ? "PASS" : "FAIL", s.same, s.n, s.kl / s.nk, now() - t);
      }
    } else if (mode == "gen") {
      const auto tok = file<int32_t>(argv[a++]);
      const int N = atoi(argv[a++]), M = (int)tok.size();
      const std::string out = argv[a++];
      std::vector<int32_t> plain;
      for (int K = 0; K <= mo.drafts; ++K) {
        m.reset_slot(0);
        m.drain();
        ring.barrier();
        double t = now();
        uint64_t n = m.prefill(0, 0, M, tok.data(), &greedy);
        SampleOut o = m.wait(n);
        const double tp = now() - t;
        int c = o.accepted[0] >= 0 ? o.accepted[0] : o.rows - 1, p = M, steps = 0;
        std::vector<int32_t> g{o.row[c].token};
        t = now();
        if (!K) {  // queued one ahead
          int32_t q = g[0];
          uint64_t ns[2];
          auto go = [&](int32_t tk) { Batch b; b.R = 1, b.tokens[0] = tk, b.pos[0] = p++, b.passes = 0; return m.launch(b); };
          ns[0] = go(q), ns[1] = go(-1);
          for (int i = 0; i < N; ++i) g.push_back(m.wait(ns[i & 1]).row[0].token), ++steps, ns[i & 1] = go(-1);
          m.drain();
        } else {
          while ((int)g.size() <= N) {
            Batch b;
            b.R = K + 1, b.spec = 1, b.passes = K;
            for (int r = 0; r <= K; ++r) b.tokens[r] = r ? o.draft[0][r - 1] : g.back(), b.pos[r] = p + r;
            o = m.wait(m.launch(b)), ++steps;
            for (int r = 0; r <= o.accepted[0]; ++r) g.push_back(o.row[r].token);
            p += o.accepted[0] + 1;
          }
        }
        const double dt = now() - t;
        const int made = (int)g.size() - 1;
        g.resize(N + 1);
        if (!K) plain = g;
        int eq = 0;
        while (eq <= N && g[eq] == plain[eq]) ++eq;
        const bool ranks = same_everywhere(g), ok = ranks && eq == N + 1;
        fails += !ok;
        if (!rk) {
          std::printf("%s gen: %d drafts: %d tokens in %.2f s, %.2f tok/s, %.2f tokens and %.1f ms a step; %s; prompt of %d in %.1f s (%.0f tok/s)\n", ok ? "PASS" : "FAIL", K, made, dt, made / dt,
                      (double)made / steps, dt * 1e3 / steps, !ranks ? "THE RANKS DIFFER" : eq == N + 1 ? "the same text as without drafts" : ("differs from the text without drafts at token " + std::to_string(eq)).c_str(), M, tp, M / tp);
          std::ofstream f(out + "." + std::to_string(K) + ".i32", std::ios::binary);
          f.write((const char*)g.data(), g.size() * 4);
        }
      }
    } else if (mode == "pp") {
      const int ctx = atoi(argv[a++]);
      if (ctx) m.fill_cache(0, ctx, 7);
      for (char* t = strtok(argv[a++], ","); t; t = strtok(nullptr, ",")) {
        const int M = atoi(t);
        std::vector<int32_t> tok(M);
        for (int i = 0; i < M; ++i) tok[i] = 1000 + (int)((uint32_t)i * 2654435761u % 100000);
        std::vector<double> ms;
        for (int k = 0; k < 3; ++k) {
          m.reset_slot(0), m.drain(), ring.barrier();
          const double t1 = now();
          m.wait(m.prefill(0, ctx, M, tok.data(), &greedy));
          ms.push_back((now() - t1) * 1e3);
        }
        std::sort(ms.begin(), ms.end());
        if (!rk) std::printf("pp: %d tokens from position %d: %.0f ms (median of 3), %.0f tok/s\n", M, ctx, ms[1], M / ms[1] * 1e3), std::fflush(stdout);
        if (M > mo.prefill_rows) continue;
        const Profile p = m.profile_prefill(0, ctx, M, tok.data());
        if (!rk) {
          std::printf("  by kernel, %.0f ms:", p.total_ms);
          for (int c = 0; c < kKClasses; ++c) if (p.ms[c] > 1) std::printf("  %s %.0f;", kclass_name(c), p.ms[c]);
          std::printf("\n"), std::fflush(stdout);
        }
      }
    } else if (mode == "bench") {
      const int ctx = atoi(argv[a++]);
      m.fill_cache(0, ctx, 7);
      for (char* t = strtok(argv[a++], ","); t; t = strtok(nullptr, ",")) {
        Batch b;
        b.R = atoi(t);
        for (int r = 0; r < b.R; ++r) b.tokens[r] = 1000 + 37 * r, b.pos[r] = ctx - 32 + r;
        for (b.passes = 0; b.passes <= mo.drafts; b.passes += std::max(mo.drafts, 1)) {
          for (int i = 0; i < 3; ++i) m.wait(m.launch(b));
          ring.barrier();
          const int S = 24;
          const double t1 = now();
          uint64_t n = 0;
          for (int i = 0; i < S; ++i) n = m.launch(b);
          m.wait(n);
          const double w = (now() - t1) * 1e3 / S;
          if (!rk) std::printf("bench: context %d, %d rows, %d draft passes: %.2f ms a step (GPU %.2f)\n", ctx, b.R, b.passes, w, m.gpu_ms(n));
          else m.gpu_ms(n);
        }
        b.passes = mo.drafts;
        const Profile p = m.profile(b);
        if (!rk) {
          std::printf("  one step kernel by kernel, %.1f ms (slower than a real step):", p.total_ms);
          for (int c = 0; c < kKClasses; ++c) if (p.ms[c] > 0.05) std::printf("  %s %.2f;", kclass_name(c), p.ms[c]);
          std::printf("\n");
        }
      }
    } else die("ring54: mode %s", mode.c_str());
    std::fflush(stdout);
    mem("now");
  }
  m.drain();
  ring.barrier();
  std::printf("rank %d: %s\n", rk, fails ? "FAILED" : "passed");
  return fails != 0;
}
