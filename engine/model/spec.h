// How many of a session's drafted tokens the next step checks. A draft costs little, but every checked draft adds a row to the
// step, and a row that turns out wrong was wasted. So this picks the number with the most expected tokens a millisecond.
//
// Host code, run on every rank: each updates its copy from the same SampleOuts with the same float operations, so all make the
// same choice without talking to each other. Keep it free of anything that can differ by rank (time, addresses, random numbers).
// Used by spec_loop (engine/server/cmd.cpp) and by engine/model/tools/ring54.cu.
#pragma once
#include <algorithm>

#include "model/model.h"

namespace glm::model {

// The cost of a verify step of one session, in ms: c1 for the first row and draft pass 1, drow for each row more with its
// draft pass. The server sets both (--spec-cost, 48 and 13: measured for GLM-5.4 on 2026-12-28); the defaults below are the
// upstream engine's and are used only by a program that sets none.
struct SpecCost {
  float c1 = 49.4f;
  float drow = 14.2f;
};

// The chance that a draft holds is looked up by its "lead": how far its score is ahead of the runner-up's (SampleOut::lead), in
// kLeadBins bins, for the first draft and for later ones apart (q). The table starts from a measurement (2026-12-28, 373 greedy
// steps of prose and code) and follows the session's own results. Without leads, p[j] is used: how often draft j + 1 was
// accepted when those before it were. choose() then takes the k (0 .. kmax) with the most expected tokens,
// 1 + p0 + p0 p1 + ..., for the cost c1 + k drow. With k = 0 draft pass 1 still runs and is compared with the sample, so the
// table keeps learning and checking starts again when it pays.
// np, the draft passes a step runs, grows when all drafts keep being chosen and shrinks when they rarely are: a pass costs
// about a tenth of a row, so one more pays from about one step in four.
inline constexpr int kLeadBins = 8;
inline int lead_bin(float x) {
  constexpr float e[kLeadBins - 1] = {.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  int i = 0;
  while (i < kLeadBins - 1 && x >= e[i]) ++i;
  return i;
}
struct SpecGate {
  float p[kMaxDrafts];
  float q[2][kLeadBins] = {{.30f, .47f, .59f, .66f, .78f, .90f, .94f, .99f}, {.20f, .23f, .29f, .39f, .56f, .68f, .86f, .96f}};
  float full = .25f;  // how often every draft there was got checked (average over 1/16)
  int np = 2;         // draft passes a step
  float look = 0.5f;  // looked-up drafts (server/lookup.h): the chance that the next one holds
  int kmax = 3;
  SpecGate() : SpecGate(3) {}
  explicit SpecGate(int kmax_, float p0 = 0.6f) : kmax(kmax_) { std::fill(p, p + kMaxDrafts, p0); }
  int passes() const { return std::min(np, kmax); }
  // a step's drafts were there and k of them chosen
  void chose(int avail, int k) {
    if (avail < passes()) return;
    full += ((k >= avail ? 1.f : 0.f) - full) / 16;
    if (full > .35f && np < kmax) ++np, full = .22f;
    else if (full < .12f && np > 1) --np, full = .22f;
  }
  int choose(const SpecCost& c, int avail, const float* lead = nullptr) const {
    float cum = 1.f, e = 1.f, best = 1.f / c.c1;
    int bk = 0;
    for (int k = 1; k <= std::min(kmax, avail); ++k) {
      cum *= lead ? q[k > 1][lead_bin(lead[k - 1])] : p[k - 1];
      e += cum;
      const float v = e / (c.c1 + (float)k * c.drow);
      if (v > best) best = v, bk = k;
    }
    return bk;
  }
  // after a verify of k drafts of which a were accepted; with k == 0, hit: whether the step's draft 1 equalled the
  // sample (-1: no draft to judge)
  void update(int k, int a, int hit, const float* lead = nullptr) {
    constexpr float b = 1.f / 8;
    if (k == 0) {
      if (hit >= 0) p[0] += b * ((float)hit - p[0]);
      if (hit >= 0 && lead) learn(q[0][lead_bin(lead[0])], hit);
      return;
    }
    for (int j = 0; j < k && j <= a; ++j) {
      p[j] += b * ((j < a ? 1.f : 0.f) - p[j]);
      if (lead) learn(q[j > 0][lead_bin(lead[j])], j < a);
    }
  }
  static void learn(float& x, int hit) { x += ((float)hit - x) / 24; }
};

// Tests' oracle drafts (the server's --spec-oracle): the draft of token n (counted from the
// run's first sample) is changed when this says so, about one in four, by a hash of n (so the verify steps accept
// runs of every length 0 .. k).
inline bool oracle_changed(uint32_t n) {
  n ^= n >> 16, n *= 0x7feb352du, n ^= n >> 15, n *= 0x846ca68bu, n ^= n >> 16;
  return (n & 3u) == 0;
}

}  // namespace glm::model
