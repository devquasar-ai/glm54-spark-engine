// pool.h: after the moves every session still has its own data, and the free pages are one run behind the growing one.
// Host only: a pool of numbers stands for the caches.
#include "server/pool.h"

#include <cstdio>
#include <cstring>
#include <random>

int main() {
  int bad = 0;
  auto want = [&](bool ok, const char* what) { std::printf("%s %s\n", ok ? "PASS" : "FAIL", what), bad += !ok; };
  {  // the case of 2026-12-29: 297 of 525 pages, at the pool's end, needs one more. 228 are free: no room for a second copy
    const auto v = srv::gather_moves({{7, 228, 297}}, 525, 7);
    want(v.size() == 1 && v[0].to == 0, "more than half the pool, at its end: moves to the start");
  }
  want(srv::gather_moves({{7, 0, 5}, {8, 9, 1}}, 10, 7).empty(), "nothing to do: no moves");
  std::mt19937 g(1);
  bool data = true, gap = true;
  for (int t = 0; t < 20000; ++t) {
    const int pages = 8 + g() % 40;
    std::vector<int> pool(pages, 0);  // the content of a page: 1000 * id + its index in the session
    std::vector<srv::Run> runs;
    for (int p = g() % 4; p < pages;) {
      const int n = std::min<int>(1 + g() % 9, pages - p);
      const uint64_t id = runs.size() + 1;
      runs.push_back({id, p, n});
      for (int k = 0; k < n; ++k) pool[p + k] = 1000 * (int)id + k;
      p += n + g() % 4;
    }
    std::shuffle(runs.begin(), runs.end(), g);
    const uint64_t grow = runs.empty() ? 0 : g() % (runs.size() + 1);
    auto after = runs;
    for (const auto& m : srv::gather_moves(runs, pages, grow))
      for (auto& r : after)
        if (r.id == m.id) {
          data &= r.page == m.from && m.to >= 0 && m.to + r.npages <= pages;
          if (data) std::memmove(&pool[m.to], &pool[m.from], r.npages * sizeof(int));
          r.page = m.to;
        }
    std::vector<int> used(pages, 0);
    int end = 0, total = 0;  // end: where the free run has to start
    for (const auto& r : after) {
      for (int k = 0; k < r.npages; ++k) data &= pool[r.page + k] == 1000 * (int)r.id + k, ++used[r.page + k];
      total += r.npages;
      if (r.id == grow) end = r.page + r.npages;
    }
    if (!grow) end = total;
    for (int k = 0; k < pages - total; ++k) gap &= used[end + k] == 0;
  }
  want(data, "20,000 random pools: every session keeps its data");
  want(gap, "20,000 random pools: all free pages follow the growing session");
  return bad != 0;
}
