// Lookup against a plain search: g++ -std=c++20 -O2 -Iengine engine/server/tests/lookup_test.cpp && ./a.out
#include "server/lookup.h"
#include <cstdio>
#include <random>
int main() {
  std::mt19937 g(1);
  srv::Lookup l;
  std::vector<int32_t> t;
  int bad = 0, hits = 0, missed = 0;
  for (int i = 0; i < 60000; ++i) {
    if (i % 5000 == 4999) { const size_t k = t.size() - g() % 900; t.resize(k), l.cut(k); }
    const int32_t x = (g() % 4 == 0 || t.size() < 50) ? g() % 30 : t[t.size() - 1 - g() % 12];
    l.add(x), t.push_back(x);
    int32_t c[5]; int len = 0;
    const int k = l.find(c, 5, &len);
    if (k) {  // what it gives stood in the text after the same last `len` tokens
      bool ok = false;
      for (size_t j = t.size() - 1; j >= 4 && !ok; --j) {
        bool m = j + k <= t.size();
        for (int q = 0; m && q < len; ++q) m = t[j - 1 - q] == t[t.size() - 1 - q];
        for (int q = 0; m && q < k; ++q) m = t[j + q] == c[q];
        ok = m;
      }
      bad += !ok, ++hits;
    } else ++missed;
  }
  std::printf("%d lookups, %d without a match, %d wrong\n", hits, missed, bad);
  return bad != 0;
}
