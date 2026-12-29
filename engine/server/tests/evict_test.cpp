// evict.h: the session on its way back from the SSD is never the one dropped to make room there. Host only.
#include "server/evict.h"

#include <cstdio>
#include <map>
#include <vector>

struct S {
  std::vector<int> disk;
  uint64_t used = 0;
};

int main() {
  int bad = 0;
  auto want = [&](bool ok, const char* what) { std::printf("%s %s\n", ok ? "PASS" : "FAIL", what), bad += !ok; };
  std::map<uint64_t, S> m{{1, {{0, 1}, 5}}, {2, {{2}, 9}}, {3, {{}, 1}}};  // 3 is in memory, the oldest of all
  want(srv::oldest_on_disk(m, {})->first == 1, "the oldest on the SSD, not the oldest in memory");
  want(srv::oldest_on_disk(m, {1})->first == 2, "the oldest is being read back: the next one goes");
  want(srv::oldest_on_disk(m, {1, 2}) == m.end(), "all protected: none goes");
  return bad != 0;
}
