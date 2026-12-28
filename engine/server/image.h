// Images in a prompt (docs/HOW-IT-WORKS.md, "Images"). The front-end sends an image as a span of h x w prompt ids and leaves the
// encoder's output in a file on rank 0's machine; here the span's ids become ids of their own (so that histories, forks and the disk
// tier compare images as they compare tokens), its rows get their (t, h, w) positions, and a prefill reads the rows it needs.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "model/config.h"
#include "model/model.h"

namespace srv {

struct ImageSpan {  // as on the wire (protocol.h)
  uint32_t start = 0, h = 0, w = 0, reserved = 0;  // prompt ids [start, start + h w)
  uint64_t hash = 0;                               // names the file
  int n() const { return (int)(h * w); }
};
static_assert(sizeof(ImageSpan) == 24, "ImageSpan is the wire's");

constexpr uint32_t kMaxImageSide = 4096, kMaxImageRows = 16384;

inline int32_t image_id(uint64_t hash, uint32_t row) {
  uint64_t x = hash + (row + 1) * 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull, x = (x ^ (x >> 27)) * 0x94d049bb133111ebull, x ^= x >> 31;
  return ::glm::model::kImageId | (int32_t)(x & 0x3fffffff);
}

// The spans in order, apart, inside the prompt and not at its end; the prompt's ids under them replaced. "" or what is wrong.
inline std::string place_images(const std::vector<ImageSpan>& im, std::vector<int32_t>& prompt) {
  size_t at = 0;
  for (const ImageSpan& s : im) {
    if (!s.h || !s.w || s.h > kMaxImageSide || s.w > kMaxImageSide || s.h * s.w > kMaxImageRows) return "an image of a bad size";
    if (s.start < at || (size_t)s.start + s.n() >= prompt.size()) return "an image outside the prompt";
    for (int r = 0; r < s.n(); ++r) prompt[s.start + r] = image_id(s.hash, r);
    at = s.start + s.n();
  }
  return "";
}

// The (t, h, w) positions of prompt rows [a, a + m): text counts on by one a row, an image's rows are (p, p + row, p + column) from
// the position p it starts at, and the text after it goes on at p + max(h, w).
inline std::vector<int32_t> image_positions(const std::vector<ImageSpan>& im, int a, int m) {
  std::vector<int32_t> c((size_t)m * 3);
  int delta = 0;  // of the text from `at` on
  int at = 0;
  auto text = [&](int e) {
    for (int p = std::max(at, a); p < std::min(e, a + m); ++p) std::fill_n(c.begin() + (std::ptrdiff_t)(p - a) * 3, 3, p + delta);
  };
  for (const ImageSpan& s : im) {
    text((int)s.start);
    const int p0 = (int)s.start + delta, w = (int)s.w;
    for (int p = std::max((int)s.start, a); p < std::min((int)s.start + s.n(), a + m); ++p) {
      const int r = p - (int)s.start;
      int32_t* o = &c[(size_t)(p - a) * 3];
      o[0] = p0, o[1] = p0 + r / w, o[2] = p0 + r % w;
    }
    at = (int)s.start + s.n(), delta += (int)std::max(s.h, s.w) - s.n();
  }
  text(a + m);
  return c;
}
// the text's position minus its cache position after the last image
inline int image_delta(const std::vector<ImageSpan>& im) {
  int d = 0;
  for (const ImageSpan& s : im) d += (int)std::max(s.h, s.w) - s.n();
  return d;
}

// The encoder's rows of the image rows in [a, a + m), in order. Files: dir/<hash, 16 hex digits>.img, u32 h, u32 w, then the rows.
inline bool read_image_rows(const std::string& dir, const std::vector<ImageSpan>& im, int a, int m, std::vector<uint16_t>& out) {
  constexpr size_t rb = (size_t)::glm::model::kDim * 2;
  out.clear();
  for (const ImageSpan& s : im) {
    const int b = std::max((int)s.start, a), e = std::min((int)s.start + s.n(), a + m);
    if (b >= e) continue;
    char name[32];
    std::snprintf(name, sizeof name, "/%016llx.img", (unsigned long long)s.hash);
    std::FILE* f = std::fopen((dir + name).c_str(), "rb");
    if (!f) return false;
    uint32_t hw[2] = {};
    const size_t n0 = out.size();
    out.resize(n0 + (size_t)(e - b) * ::glm::model::kDim);
    const bool ok = std::fread(hw, 4, 2, f) == 2 && hw[0] == s.h && hw[1] == s.w &&
                    std::fseek(f, (long)(8 + (size_t)(b - (int)s.start) * rb), SEEK_SET) == 0 &&
                    std::fread(out.data() + n0, rb, (size_t)(e - b), f) == (size_t)(e - b);
    std::fclose(f);
    if (!ok) return false;
  }
  return true;
}

}  // namespace srv
