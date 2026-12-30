// Where the pool's sessions move so that its free pages become one run (Server::gather in serve.cpp). Kept apart from the
// server so that it can be tested without a GPU: tests/pool_test.cpp.
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace srv {

struct Run {  // a session's pages: [page, page + npages)
  uint64_t id;
  int page, npages;
};
struct Move {
  uint64_t id;
  int from, to;  // first pages
};

// The moves, in an order in which none overwrites pages that a later one still has to read (a move may overlap itself:
// Model::cache_copy allows that). Session `grow` and those below it go down, those above it go up to the pool's end, so all
// free pages end up right behind `grow`, which can then extend in place. That needs no second copy of it, so a session may
// grow to the whole pool. grow = 0: all go down, the free pages are at the end.
inline std::vector<Move> gather_moves(std::vector<Run> runs, int pages, uint64_t grow) {
  std::sort(runs.begin(), runs.end(), [](const Run& a, const Run& b) { return a.page < b.page; });
  size_t low = runs.size();  // how many go down
  for (size_t i = 0; i < runs.size(); ++i)
    if (grow && runs[i].id == grow) low = i + 1;
  std::vector<Move> v;
  int at = 0;
  for (size_t i = 0; i < low; ++i) {  // lowest first
    if (runs[i].page != at) v.push_back({runs[i].id, runs[i].page, at});
    at += runs[i].npages;
  }
  at = pages;
  for (size_t i = runs.size(); i-- > low;) {  // highest first
    at -= runs[i].npages;
    if (runs[i].page != at) v.push_back({runs[i].id, runs[i].page, at});
  }
  return v;
}

}  // namespace srv
