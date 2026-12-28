// image.h: spans, positions (against a plain walk over the prompt), pseudo ids, row files. g++ -std=c++20 -I engine ... && ./a.out
#include "server/image.h"

#include <cstdlib>
#include <random>
#include <set>

#include "server/lookup.h"
using namespace srv;
#define CHECK(x) do { if (!(x)) { std::printf("FAILED line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

int main() {
  std::mt19937 g(1);
  for (int it = 0; it < 300; ++it) {
    std::vector<ImageSpan> im;
    std::vector<int32_t> prompt, want;
    int p = 0;  // the reference's rule: an image starts at the running position, which then goes on at the largest one + 1
    auto text = [&](int n) { for (; n--; ++p) prompt.push_back(5), want.insert(want.end(), {p, p, p}); };
    text(1 + g() % 50);
    for (int k = g() % 5; k--;) {
      const uint32_t h = 1 + g() % 20, w = 16 + g() % 20;
      im.push_back({(uint32_t)prompt.size(), h, w, 0, g()});
      int top = p;
      for (uint32_t r = 0; r < h * w; ++r) {
        const int y = p + r / w, x = p + r % w;
        prompt.push_back(5), want.insert(want.end(), {p, y, x}), top = std::max({top, x, y});
      }
      p = top + 1;
      text(1 + g() % 30);
    }
    const int n = (int)prompt.size();
    CHECK(place_images(im, prompt) == "");
    CHECK(image_positions(im, 0, n) == want);
    CHECK(want.back() - (n - 1) == image_delta(im));
    for (int j = 0; j < 20; ++j) {
      const int a = g() % n, m = 1 + g() % (n - a);
      CHECK(image_positions(im, a, m) == std::vector<int32_t>(want.begin() + a * 3, want.begin() + (a + m) * 3));
    }
    std::set<int32_t> ids;
    size_t rows = 0;
    for (const int32_t t : prompt) if (t != 5) { CHECK(t >= glm::model::kImageId); ids.insert(t), ++rows; }
    size_t want_rows = 0;
    for (auto& s : im) want_rows += s.n();
    CHECK(rows == want_rows && ids.size() == rows);
  }
  std::vector<int32_t> pr(100, 5);
  CHECK(place_images({{90, 2, 8, 0, 1}}, pr) != "" && place_images({{84, 2, 8, 0, 1}}, pr) != "" && place_images({{83, 2, 8, 0, 1}}, pr) == "");
  CHECK(place_images({{10, 2, 8, 0, 1}, {20, 2, 8, 0, 1}}, pr) != "" && place_images({{0, 0, 8, 0, 1}}, pr) != "");
  CHECK(place_images({{0, 70000, 70000, 0, 1}}, pr) != "");
  // the rows of a file, any part of two images
  const std::string dir = std::string(std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp");
  auto put = [&](uint64_t hash, uint32_t h, uint32_t w, uint16_t v) {
    char nm[40];
    std::snprintf(nm, sizeof nm, "/%016llx.img", (unsigned long long)hash);
    std::FILE* f = std::fopen((dir + nm).c_str(), "wb");
    std::fwrite(&h, 4, 1, f), std::fwrite(&w, 4, 1, f);
    for (uint32_t r = 0; r < h * w; ++r) { std::vector<uint16_t> x(6144, v + r); std::fwrite(x.data(), 2, 6144, f); }
    std::fclose(f);
    return dir + nm;
  };
  const std::string f1 = put(0xfeed0001, 2, 8, 100), f2 = put(0xfeed0002, 4, 8, 500);
  const std::vector<ImageSpan> im = {{10, 2, 8, 0, 0xfeed0001}, {30, 4, 8, 0, 0xfeed0002}};
  std::vector<uint16_t> o;
  CHECK(read_image_rows(dir, im, 20, 25, o) && o.size() == (6 + 15) * 6144u);
  for (int i = 0; i < 21; ++i) CHECK(o[i * 6144] == (i < 6 ? 110 + i : 500 + i - 6) && o[i * 6144 + 6143] == o[i * 6144]);
  CHECK(read_image_rows(dir, im, 0, 10, o) && o.empty());
  CHECK(!read_image_rows(dir, {{10, 2, 9, 0, 0xfeed0001}}, 0, 50, o) && !read_image_rows(dir, {{10, 2, 8, 0, 3}}, 0, 50, o));
  std::remove(f1.c_str()), std::remove(f2.c_str());
  CHECK(kLookIds == glm::model::kImageId);
  Lookup l;  // text, then an image: the drafts stop before it
  for (int k = 0; k < 2; ++k) { for (int i = 0; i < 20; ++i) l.add(i); if (!k) { l.add(21); for (int i = 0; i < 9; ++i) l.add(image_id(1, i)); } }
  int32_t c[8]; int len;
  CHECK(l.find(c, 8, &len) == 1 && c[0] == 21);
  std::printf("image_test: all ok\n");
}
