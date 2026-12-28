// Drafts looked up in the text (docs/HOW-IT-WORKS.md): where the last tokens stood before, in the prompt or the answer, the tokens after them
// are the guess. Every rank keeps the same texts and so makes the same guesses: only host memory, no messages in the decode loop. The verify
// step checks them like any draft, so the tokens stay those of plain decoding.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <vector>

namespace srv {

constexpr int32_t kLookIds = 0x40000000;  // model::kImageId: ids from here on are image rows

class Lookup {
 public:
  static constexpr int kGram = 4, kBits = 19;  // a match is at least kGram tokens
  Lookup() : last_(1u << kBits, 0) {}
  void add(int32_t tok) {
    t.push_back(tok);
    const size_t n = t.size();
    if (n > kGram) last_[hash(&t[n - 1 - kGram])] = (uint32_t)(n - 1);  // the gram before tok is followed by position n - 1
  }
  void cut(size_t n) { t.resize(std::min(n, t.size())); }  // stale places are seen by find()
  // up to `max` tokens that followed the latest earlier place of the last kGram; len: how many tokens match there (up to 32)
  int find(int32_t* out, int max, int* len) const {
    const size_t n = t.size();
    *len = 0;
    if (n <= kGram) return 0;
    const size_t j = last_[hash(&t[n - kGram])];
    if (j < kGram || j >= n) return 0;
    int l = 0;
    while (l < 32 && (size_t)l < j && t[j - 1 - l] == t[n - 1 - l]) ++l;
    if (l < kGram) return 0;
    *len = l;
    int k = 0;  // an image's rows are no drafts
    while (k < max && j + (size_t)k < n && t[j + (size_t)k] < kLookIds) ++k;
    std::copy(t.begin() + (std::ptrdiff_t)j, t.begin() + (std::ptrdiff_t)j + k, out);
    return k;
  }
  std::vector<int32_t> t;

 private:
  static uint32_t hash(const int32_t* p) {
    uint64_t h = 0;
    for (int i = 0; i < kGram; ++i) h = (h ^ (uint32_t)p[i]) * 0x9e3779b97f4a7c15ull, h ^= h >> 29;
    return (uint32_t)(h >> 20) & ((1u << kBits) - 1);
  }
  std::vector<uint32_t> last_;
};

// The sessions' texts, the least recently used dropped: the same calls on every rank give the same store.
class LookupStore {
 public:
  static constexpr size_t kMax = 20;  // more than the sessions of a run
  Lookup& at(uint64_t id) {
    auto it = m_.find(id);
    if (it == m_.end()) {
      if (m_.size() >= kMax)
        m_.erase(std::min_element(m_.begin(), m_.end(), [](auto& a, auto& b) { return a.second.used < b.second.used; }));
      it = m_.emplace(id, Item{}).first;
    }
    it->second.used = ++clock_;
    return it->second.l;
  }
  // the text of `id` becomes its first `keep` tokens and the n at `tail`
  Lookup& sync(uint64_t id, size_t keep, const int32_t* tail, size_t n) {
    Lookup& l = at(id);
    l.cut(keep);
    for (size_t i = 0; i < n; ++i) l.add(tail[i]);
    return l;
  }

 private:
  struct Item {
    Lookup l;
    uint64_t used = 0;
  };
  std::map<uint64_t, Item> m_;
  uint64_t clock_ = 0;
};

}  // namespace srv
