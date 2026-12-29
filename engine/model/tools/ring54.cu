// GLM-5.4 on the four Sparks, one load (every rank with the same arguments; rank 0 prints):
//   ring54 [--fleet FILE] [--rank r] --weights PATH (%d: the rank) | --synthetic   [--local: one box, loop-back, no network]
//          [--max-ctx N] [--drafts K] mode...
//   ref TOKENS.i32 REFDIR   the prompt in eager 16-row steps against ref54.py (hidden rows, logits)
//   deep TOKENS.i32 OUT L W    the last L rows of a long text (logits into OUT.<k>.f32), the W tokens before them written by
//                           prefill, by eager 16-row steps, by graph steps of 3 rows whose last row is a wrong draft
//   paths TOKENS.i32 WHICH  (with --page 1024 --slots 100) a long text cached in one go (o) and in other ways: pieces (p),
//                           moved between pieces (m), decoded beside another session (b), 1 to 3 rows a step sampled at
//                           temperature 1 with rejected drafts (t); their last 128 rows' KL against o, the caches' differing bytes
//   score[16] TOKENS.i32 FROM OUT  (16: by eager 16-row decode steps, not prefill) each token's probability given the ones before it, from position FROM on: OUT.f32 rows of
//                           (p of the token, the mass above it, the best token, its p)
//   combos TOKENS.i32 CTX N   N tokens after CTX written by graph steps of every (rows, draft passes) and by a random mix of
//                           them, with rejected drafts, sampled at temperature 1: the caches' bytes against eager steps'
//   soak TOKENS.i32 CTX N    combos' random mix alone, over many tokens: each rank names the cache entries that differ
//   gen TOKENS.i32 N OUT    N greedy tokens after the prompt, without drafts, then with 1 .. K; the ids into OUT
//   pp CTX M,M..            prompt processing: M positions from CTX on (over a filled cache), tok/s
//   ppsweep CTX M PxB,..    the same M positions with P overlapped pieces and B blocks a collective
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
#include "model/spec.h"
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

struct Keep54 : Sink {
  std::vector<float> x;
  void logits(const int32_t*, int R, const float* full, bool mtp) override { if (!mtp) x.insert(x.end(), full, full + (size_t)R * kVocab); }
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
    else if (s == "--draft-head") mo.draft_head_q4 = std::string(argv[++a]) == "q4";
    else if (s == "--cross") co.cross = atoi(argv[++a]);
    else if (s == "--page") mo.page = atoi(argv[++a]);
    else if (s == "--slots") mo.slots = atoi(argv[++a]);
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
    } else if (mode == "deep") {
      const auto tok = file<int32_t>(argv[a++]);
      const std::string out = argv[a++];
      const int L = atoi(argv[a++]), W = atoi(argv[a++]), M = (int)tok.size(), q = M - L;
      struct Keep : Sink {
        std::vector<float> x;
        void logits(const int32_t*, int R, const float* full, bool mtp) override { if (!mtp) x.insert(x.end(), full, full + (size_t)R * kVocab); }
      };
      const char* how[3] = {"prefill", "eager 16-row steps", "graph steps, every third row a wrong draft"};
      for (int k = 0; k < 3; ++k) {
        m.reset_slot(0), m.drain(), ring.barrier();
        const double t = now();
        int p = k ? q - W : q;
        m.wait(m.prefill(0, 0, p, tok.data(), &greedy));
        while (p < q) {
          Batch b;
          const int n = k == 1 ? std::min(16, q - p) : std::min(2, q - p);
          b.R = k == 1 ? n : n + 1, b.passes = k == 1 ? 0 : std::min(2, mo.drafts), b.spec = k == 2;
          for (int r = 0; r < b.R; ++r) b.tokens[r] = r < n ? tok[p + r] : (tok[p + r] + 777) % 150000, b.pos[r] = p + r;
          if (k == 1) b.flags = kFlagLogits;
          struct Null : Sink {} none;
          m.wait(k == 1 ? m.launch(b, &none) : m.launch(b)), p += n;
        }
        Keep sk;
        for (; p < M; p += 16) {
          Batch b;
          b.R = std::min(16, M - p), b.passes = 0, b.flags = kFlagLogits;
          for (int r = 0; r < b.R; ++r) b.tokens[r] = tok[p + r], b.pos[r] = p + r;
          m.wait(m.launch(b, &sk));
        }
        if (rk) continue;
        double nll = 0;
        int hit = 0;
        for (int i = 0; i + 1 < L; ++i) {
          const float* z = &sk.x[(size_t)i * kVocab];
          const float mx = *std::max_element(z, z + kVocab);
          double t2 = 0;
          for (int j = 0; j < kVocab; ++j) t2 += std::exp(z[j] - mx);
          nll += mx + std::log(t2) - z[tok[q + i + 1]], hit += z[tok[q + i + 1]] == mx;
        }
        std::ofstream((out + "." + std::to_string(k) + ".f32"), std::ios::binary).write((const char*)sk.x.data(), sk.x.size() * 4);
        std::printf("deep: %d tokens, the %d before the last %d written by %s: next token right %d/%d, mean -log p %.4f; %.0f s\n", M, W, L, how[k], hit, L - 1, nll / (L - 1), now() - t), std::fflush(stdout);
      }
    } else if (mode == "paths") {
      const auto tok = file<int32_t>(argv[a++]);
      const std::string which = argv[a++];
      const int M = (int)tok.size(), q = M - 128, S1 = 1, S2 = 50;
      const Sampling warm = [] { Sampling x; x.temperature = 1.f, x.top_p = .95f, x.seed = 5; return x; }();
      std::vector<float> base;
      const size_t pb = m.cache_pos_bytes() * mo.page;
      std::vector<uint8_t> c0, c1(pb);
      for (char w : which) {
        for (int x = 0; x < mo.slots; ++x) m.reset_slot(x);
        m.drain(), ring.barrier();
        const double t = now();
        int sl = S1;
        auto pf = [&](int x, int y) { m.wait(m.prefill(sl, x, y - x, tok.data() + x, &greedy)), m.drain(); };
        if (w == 'o') pf(0, q);
        else if (w == 'p') pf(0, 25345), pf(25345, 25399), pf(25399, 25429), pf(25429, 25649), pf(25649, q);
        else if (w == 'm') pf(0, 25649), m.cache_copy(S2, S1, 25649), m.reset_slot(S2), sl = S2, pf(25649, q);
        else {
          const int d0 = q - 2400;
          pf(0, d0);
          if (w == 'b') sl = S2, pf(0, 800), sl = S1;
          for (int p = d0, n = 0; p < q; ++n) {
            Batch b;
            const int k = std::min(w == 'b' ? 2 : n % 3, q - 1 - p), good = w == 'b' ? 1 : (n / 3) % (k + 1);
            for (int r = 0; r <= k; ++r) b.tokens[b.R] = r <= good ? tok[p + r] : 5000 + r, b.pos[b.R] = p + r, b.slot[b.R] = S1, ++b.R;
            if (w == 'b') {
              b.nsess = 2, b.sp[1] = warm;
              for (int r = 0; r < 3; ++r) b.tokens[b.R] = tok[800 + n % 1000 + r], b.pos[b.R] = 800 + n % 1000 + r, b.slot[b.R] = S2, b.sess[b.R] = 1, ++b.R;
            }
            b.sp[0] = warm, b.spec = 1, b.passes = 2;
            m.wait(m.launch(b)), p += std::min(good, k) + 1;
          }
        }
        // the cache against o's, by page: the share of bytes that differ
        std::vector<int> bad;
        double tot = 0;
        for (int g = 0; g * mo.page + mo.page <= q; ++g) {
          m.cache_get(sl + g, 0, mo.page, c1.data(), mo.page);
          if (w == 'o') { c0.insert(c0.end(), c1.begin(), c1.end()); continue; }
          size_t d = 0;
          for (size_t i = 0; i < pb; i += 7) d += c1[i] != c0[g * pb + i];
          const double f = 7. * d / pb;
          tot += f;
          bad.push_back((int)(100 * f + .5));
        }
        Keep54 sk;
        for (int p = q; p < M; p += 16) {
          Batch b;
          b.R = 16, b.passes = 0, b.flags = kFlagLogits;
          for (int r = 0; r < 16; ++r) b.tokens[r] = tok[p + r], b.pos[r] = p + r, b.slot[r] = sl;
          m.wait(m.launch(b, &sk));
        }
        std::string line;
        for (int x : bad) line += " " + std::to_string(x);
        if (!rk) {
          if (w == 'o') base = sk.x;
          double kl = 0, worst = 0;
          for (int i = 0; i < 128; ++i) {
            const float *x = &sk.x[(size_t)i * kVocab], *y = &base[(size_t)i * kVocab];
            auto lse = [](const float* z) { const double mx = *std::max_element(z, z + kVocab); double u = 0; for (int j = 0; j < kVocab; ++j) u += std::exp(z[j] - mx); return mx + std::log(u); };
            const double lx = lse(x), ly = lse(y);
            double k = 0;
            for (int j = 0; j < kVocab; ++j) k += std::exp(y[j] - ly) * ((y[j] - ly) - (x[j] - lx));
            kl += k / 128, worst = std::max(worst, k);
          }
          std::printf("paths %c: KL against one go %.5f, worst %.4f; %.0f s\n", w, kl, worst, now() - t);
        }
        if (w != 'o') std::printf("paths %c rank %d: %% of cache bytes differing by page:%s\n", w, rk, line.c_str());
        std::fflush(stdout);
      }
    } else if (mode == "score" || mode == "score16") {
      const auto tok = file<int32_t>(argv[a++]);
      const int from = atoi(argv[a++]), M = (int)tok.size();
      const std::string out = argv[a++];
      struct Score : Sink {
        const std::vector<int32_t>* tok;
        std::vector<float> x;
        void logits(const int32_t* pos, int R, const float* full, bool mtp) override {
          for (int r = 0; !mtp && r < R; ++r) {
            const int p = pos[r];
            if (p + 1 >= (int)tok->size()) continue;
            const float *z = full + (size_t)r * kVocab, v = z[(*tok)[p + 1]];
            const int b = (int)(std::max_element(z, z + kVocab) - z);
            double all = 0, above = 0;
            for (int j = 0; j < kVocab; ++j) {
              if (z[j] < z[b] - 40) continue;
              const double e = std::exp((double)z[j] - z[b]);
              all += e, above += z[j] > v ? e : 0;
            }
            for (double y : {std::exp((double)v - z[b]) / all, above / all, (double)b, 1 / all}) x.push_back((float)y);
          }
        }
      } sk;
      sk.tok = &tok;
      const double t = now();
      m.reset_slot(0), m.wait(m.prefill(0, 0, from, tok.data(), &greedy));
      if (mode == "score") m.prefill(0, from, M - from, tok.data() + from, nullptr, kFlagLogits, &sk);
      else
        for (int p = from; p < M; p += 16) {
          Batch b;
          b.R = std::min(16, M - p), b.passes = 0, b.flags = kFlagLogits;
          for (int r = 0; r < b.R; ++r) b.tokens[r] = tok[p + r], b.pos[r] = p + r;
          m.wait(m.launch(b, &sk));
        }
      if (!rk) {
        std::ofstream(out + ".f32", std::ios::binary).write((const char*)sk.x.data(), sk.x.size() * 4);
        std::printf("score: %zu tokens; %.0f s\n", sk.x.size() / 4, now() - t), std::fflush(stdout);
      }
    } else if (mode == "combos") {
      const auto tok = file<int32_t>(argv[a++]);
      const int C = atoi(argv[a++]), N = atoi(argv[a++]);  // multiples of 4
      Sampling warm;
      warm.temperature = 1.f, warm.top_p = .95f, warm.seed = 5;
      m.reset_slot(0), m.wait(m.prefill(0, 0, C, tok.data(), &greedy));
      const size_t eb = m.cache_pos_bytes();
      std::vector<uint8_t> want(eb * N), got(eb * N);
      auto eager = [&](int shift) {
        for (int p = C; p < C + N; p += 16) {
          Batch b;
          b.R = std::min(16, C + N - p), b.passes = 0, b.flags = kFlagLogits;
          for (int r = 0; r < b.R; ++r) b.tokens[r] = tok[p + r + shift], b.pos[r] = p + r;
          Sink none;
          m.wait(m.launch(b, &none));
        }
      };
      eager(0), m.cache_get(0, C, N, want.data(), N);
      uint32_t rnd = 12345;
      for (int k : {1, 2, 4, 5, 7, 8, 9}) {  // 3 (rows - 1) + passes, then the mix
        eager(777);  // other tokens' entries: a step that writes nothing shows
        const double t = now();
        int steps = 0;
        for (int p = C; p < C + N; ++steps) {
          rnd = rnd * 1664525u + 1013904223u;
          const int c = k < 9 ? k : 3 * (int)((rnd >> 16) % 3) + 1 + (int)((rnd >> 20) % 2), R = std::min(c / 3 + 1, C + N - p), good = (int)((rnd >> 24) % R);
          Batch b;
          b.R = R, b.spec = 1, b.passes = c % 3, b.sp[0] = warm;
          for (int r = 0; r < R; ++r) b.tokens[r] = r <= good ? tok[p + r] : 5000 + r, b.pos[r] = p + r;
          m.wait(m.launch(b)), p += good + 1;
        }
        m.cache_get(0, C, N, got.data(), N);
        // by cache array: entries of every pass (352 B), then the index keys (256 B)
        size_t bad = 0, all = 0, off = 0, first = N;
        while (off < want.size()) {
          const size_t w = off < (size_t)kKvCaches * 352 * (N / 4) ? 352 : 256;
          for (int e = 0; e < N / 4; ++e, off += w, ++all)
            if (w == 352 ? all / (N / 4) != (size_t)kMtpPass : off < want.size() - (size_t)N / 4 * 256)  // not the MTP layer's
            if (std::memcmp(&want[off], &got[off], w)) ++bad, first = std::min(first, (size_t)e * 4);
        }
        double x = bad, xs[4] = {x, x, x, x};
        if (co.mode == comm::Options::kRing) ring.allgather_host(&x, xs, 8);
        if (!rk) std::printf("combos %s: %d tokens in %d steps, %.1f ms a step; entries that differ, by rank: %.0f %.0f %.0f %.0f of %zu; the first at %zu\n", k < 9 ? ("rows " + std::to_string(k / 3 + 1) + " passes " + std::to_string(k % 3)).c_str() : "mix", N, steps, (now() - t) * 1e3 / steps, xs[0], xs[1], xs[2], xs[3], all, first), std::fflush(stdout);
      }
    } else if (mode == "soak") {
      const auto tok = file<int32_t>(argv[a++]);
      const int C = atoi(argv[a++]), N = atoi(argv[a++]), Q = 1024;  // multiples of 4; N of Q
      Sampling warm;
      warm.temperature = 1.f, warm.top_p = .95f, warm.seed = 5;
      m.reset_slot(0), m.wait(m.prefill(0, 0, C, tok.data(), &greedy));
      const size_t eb = m.cache_pos_bytes();
      std::vector<uint8_t> want(eb * N), got(eb * Q), first(eb * N), zero(eb * Q, 0);
      double t = now();
      uint32_t rnd = 777;
      int steps = 0;
      for (int p = C, done = 0; p < C + N; ++steps) {
        rnd = rnd * 1664525u + 1013904223u;
        const int R = std::min((int)((rnd >> 16) % 3) + 1, C + N - p), good = (int)((rnd >> 24) % R);
        Batch b;
        b.R = R, b.spec = 1, b.passes = 1 + (int)((rnd >> 20) % 2), b.sp[0] = warm;
        for (int r = 0; r < R; ++r) b.tokens[r] = r <= good ? tok[p + r] : 5000 + r, b.pos[r] = p + r;
        m.wait(m.launch(b)), p += good + 1;
        for (; done + Q <= p - C; done += Q) {  // as written, to tell a bad write from a later overwrite
          m.cache_get(0, C + done, Q, first.data() + eb * done, Q);
          if (!rk) std::printf("soak: %d tokens, %d steps, %.0f s\n", done + Q, steps, now() - t), std::fflush(stdout);
        }
      }
      auto report = [&](const char* what, const uint8_t* x, const uint8_t* y, int at) {
        size_t off = 0, bad = 0;
        for (int arr = 0; off < eb * Q; ++arr) {
          const size_t w = arr < kKvCaches ? 352 : 256;
          for (int e = 0; e < Q / 4; ++e, off += w)
            if (arr != kMtpPass && off < eb * Q - (size_t)Q / 4 * 256 && std::memcmp(x + off, y + off, w) && ++bad <= 6)
              std::printf("soak rank %d: %s: array %d position %d\n", rk, what, arr, at + 4 * e + rk);
        }
        if (bad) std::printf("soak rank %d: %s: block at %d: %zu entries\n", rk, what, at, bad), std::fflush(stdout);
        return bad;
      };
      size_t over = 0, wrong = 0;
      for (int d = 0; d < N; d += Q) {
        m.cache_get(0, C + d, Q, got.data(), Q);
        over += report("changed after it was written", first.data() + eb * d, got.data(), C + d);
      }
      for (int d = 0; d < N; d += Q) m.cache_put(0, C + d, Q, zero.data(), Q);
      Sink none;
      for (int p = C; p < C + N; p += 16) {
        Batch b;
        b.R = 16, b.passes = 0, b.flags = kFlagLogits;
        for (int r = 0; r < 16; ++r) b.tokens[r] = tok[p + r], b.pos[r] = p + r;
        m.wait(m.launch(b, &none));
      }
      for (int d = 0; d < N; d += Q) {
        m.cache_get(0, C + d, Q, got.data(), Q);
        wrong += report("differs from the eager steps", got.data(), first.data() + eb * d, C + d);
      }
      std::printf("soak rank %d: finished: %d tokens, %d steps; %zu entries overwritten, %zu written differently; %.0f s\n", rk, N, steps, over, wrong, now() - t), std::fflush(stdout);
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
    } else if (mode == "ppsweep") {
      const int ctx = atoi(argv[a++]), M = atoi(argv[a++]);
      if (ctx) m.fill_cache(0, ctx, 7);
      std::vector<int32_t> tok(M);
      for (int i = 0; i < M; ++i) tok[i] = 1000 + (int)((uint32_t)i * 2654435761u % 100000);
      for (char* t = strtok(argv[a++], ","); t; t = strtok(nullptr, ",")) {
        int pc = 2, bl = 4;
        std::sscanf(t, "%dx%d", &pc, &bl);
        m.set_prefill(pc, bl);
        double best = 1e30;
        for (int k = 0; k < 2; ++k) {
          m.reset_slot(0), m.drain(), ring.barrier();
          const double t1 = now();
          m.wait(m.prefill(0, ctx, M, tok.data(), &greedy));
          best = std::min(best, now() - t1);
        }
        if (!rk) std::printf("ppsweep: %d tokens from %d, %d pieces, %d blocks: %.0f ms (best of 2), %.0f tok/s\n", M, ctx, pc, bl, best * 1e3, M / best), std::fflush(stdout);
      }
    } else if (mode == "gated") {  // gated TOKENS N C1 DROW [plain.i32]: the drafts chosen by the gate, up to --drafts; checked against a plain run's text
      const auto tok = file<int32_t>(argv[a++]);
      const int N = atoi(argv[a++]), M = (int)tok.size();
      SpecCost cost;
      cost.c1 = atof(argv[a++]), cost.drow = atof(argv[a++]);
      const auto plain = file<int32_t>(argv[a++]);
      SpecGate g(mo.drafts);
      m.reset_slot(0), m.drain(), ring.barrier();
      SampleOut o = m.wait(m.prefill(0, 0, M, tok.data(), &greedy));
      std::vector<int32_t> out{o.row[o.accepted[0] >= 0 ? o.accepted[0] : o.rows - 1].token};
      double t = now();
      int steps = 0, rows = 0, passes = 0, p = M;
      while ((int)out.size() <= N) {
        const int av = o.drafts, k = g.choose(cost, av, o.lead[0]);
        g.chose(av, k);
        Batch b;
        b.R = k + 1, b.spec = 1, b.passes = g.passes();
        for (int r = 0; r <= k; ++r) b.tokens[r] = r ? o.draft[0][r - 1] : out.back(), b.pos[r] = p + r;
        float ld[kMaxDrafts];
        std::copy(o.lead[0], o.lead[0] + kMaxDrafts, ld);
        const int d0 = o.draft[0][0];
        o = m.wait(m.launch(b));
        const int c = o.accepted[0];
        g.update(k, c, k ? -1 : (int)(d0 == o.row[0].token), ld);
        for (int r = 0; r <= c; ++r) out.push_back(o.row[r].token);
        p += c + 1, ++steps, rows += k, passes += b.passes;
      }
      t = now() - t;
      size_t eq = 0;
      while (eq < plain.size() && eq < out.size() && plain[eq] == out[eq]) ++eq;
      const bool ok = eq == std::min(plain.size(), out.size());
      fails += !ok;
      if (!rk) std::printf("%s gated: up to %d drafts, cost %.0f + %.0f: %.2f tok/s, %.2f tokens and %.1f ms a step, %.2f drafts checked of %.2f; %s (%zu tokens)\n", ok ? "PASS" : "FAIL", mo.drafts, cost.c1, cost.drow,
                           (out.size() - 1) / t, (out.size() - 1.) / steps, t * 1e3 / steps, (double)rows / steps, (double)passes / steps, ok ? "the plain text" : "ANOTHER TEXT", eq);
    } else if (mode == "graphs") {  // graphs: what the recorded steps take, 1 .. 12 rows with 1 .. --drafts passes
      m.fill_cache(0, 2048, 7);
      const double a0 = avail_gib(), t = now();
      int n = 0;
      for (int R = 1; R <= 12; ++R)
        for (int P = 1; P <= mo.drafts; ++P, ++n) {
          Batch b;
          b.R = R, b.passes = P;
          for (int r = 0; r < R; ++r) b.tokens[r] = 1000 + 37 * r, b.pos[r] = 2000 + r;
          for (int i = 0; i < 3; ++i) m.wait(m.launch(b));
        }
      if (!rk) std::printf("graphs: %d of them in %.1f s, %.2f GiB\n", n, now() - t, a0 - avail_gib());
    } else if (mode == "leads") {  // leads TOKENS N OUT: --drafts K each step, all verified; a line a step: accepted, K leads
      const auto tok = file<int32_t>(argv[a++]);
      const int N = atoi(argv[a++]), M = (int)tok.size(), K = mo.drafts;
      std::ofstream f(argv[a++]);
      m.reset_slot(0), m.drain(), ring.barrier();
      SampleOut o = m.wait(m.prefill(0, 0, M, tok.data(), &greedy));
      int32_t last = o.row[o.accepted[0] >= 0 ? o.accepted[0] : o.rows - 1].token;
      const double t = now();
      int steps = 0;
      for (int p = M, n = 0; n < N; ++steps) {
        Batch b;
        b.R = K + 1, b.spec = 1, b.passes = K;
        for (int r = 0; r <= K; ++r) b.tokens[r] = r ? o.draft[0][r - 1] : last, b.pos[r] = p + r;
        float ld[kMaxDrafts];
        std::copy(o.lead[0], o.lead[0] + K, ld);
        o = m.wait(m.launch(b));
        const int c = o.accepted[0];
        if (!rk) {
          f << c;
          for (int k = 0; k < K; ++k) f << ' ' << ld[k];
          f << '\n';
        }
        p += c + 1, n += c + 1, last = o.row[c].token;
      }
      if (!rk) std::printf("leads: %d steps, %.1f ms a step\n", steps, (now() - t) * 1e3 / steps);
    } else if (mode == "windows") {  // windows CTX R,R.. w1:w2:w3:w4:full:row:row3:gbps:early:quit ...: the settings in turn, twice over
      const int ctx = atoi(argv[a++]);
      std::vector<int> rows;
      for (char* t = strtok(argv[a++], ","); t; t = strtok(nullptr, ",")) rows.push_back(atoi(t));
      m.fill_cache(0, ctx, 7);
      std::vector<std::string> sets;
      while (a < argc && std::strchr(argv[a], ':')) sets.push_back(argv[a++]);
      std::vector<double> best(sets.size() * rows.size(), 1e9);
      for (int turn = 0; turn < 2; ++turn)
        for (size_t s = 0; s < sets.size(); ++s) {
          Model::Windows w;
          int early = 0, quit = 1;
          std::sscanf(sets[s].c_str(), "%f:%f:%f:%f:%f:%f:%f:%f:%d:%d", &w.us[0], &w.us[1], &w.us[2], &w.us[3], &w.full, &w.row, &w.row3, &w.gbps, &early, &quit);
          w.early = early, w.quit = quit;
          m.set_windows(w);
          for (size_t q = 0; q < rows.size(); ++q) {
            Batch b;
            b.R = rows[q], b.passes = 0;
            for (int r = 0; r < b.R; ++r) b.tokens[r] = 1000 + 37 * r, b.pos[r] = ctx - 32 + r;
            for (int i = 0; i < 3; ++i) m.wait(m.launch(b));
            ring.barrier();
            const int S = 16;
            const double t1 = now();
            uint64_t n = 0;
            for (int i = 0; i < S; ++i) n = m.launch(b);
            m.wait(n);
            double& d = best[s * rows.size() + q];
            d = std::min(d, (now() - t1) * 1e3 / S);
          }
        }
      if (!rk) for (size_t s = 0; s < sets.size(); ++s) {
        std::printf("windows: %-44s", sets[s].c_str());
        for (size_t q = 0; q < rows.size(); ++q) std::printf("  %d rows %.2f ms", rows[q], best[s * rows.size() + q]);
        std::printf("\n");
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
