// The disk tier over a stop and start, with the file kept as it is, cut and grown: disk_test DIR (a new directory)
#include <sys/stat.h>
#include <cstdio>
#include <cstring>
#include "common/check.h"
#include "server/disk.h"
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const std::string b = std::string(argv[1]) + "/d/rank0";
  constexpr size_t kPage = 1 << 20;
  constexpr uint64_t kRun = 77;
  int bad = 0;
  auto want = [&](bool ok, const char* what) { std::printf("%s %s\n", ok ? "PASS" : "FAIL", what), bad += !ok; };
  auto size = [&] { struct stat s{}; return stat((b + ".spill").c_str(), &s) == 0 ? (long)(s.st_size / kPage) : -1l; };
  auto same = [&](srv::Disk& d, int n) {
    for (int p = 0; p < n; ++p) {
      if (!d.read_page(p)) return false;
      for (size_t i = 0; i < kPage; ++i) if (((uint8_t*)d.staging())[i] != (uint8_t)(p * 7 + 1)) return false;
    }
    return true;
  };
  auto fill = [&](srv::Disk& d, int p) { std::memset(d.staging(), (uint8_t)(p * 7 + 1), kPage), d.write_page(p); };
  int n = 0;
  std::string why;
  { srv::Disk d(b, 8, kPage, 0, kRun); for (int p = 0; p < 8; ++p) fill(d, p); d.keep(5); }
  want(srv::Disk::kept_check(b, kRun, kPage, 60, &n, &why) == 5 && n == 8 && size() == 8, "a planned stop leaves the file");
  want(srv::Disk::kept_check(b, kRun + 1, kPage, 60, &n, &why) == 0, "another build does not take it");
  { srv::Disk d(b, 8, kPage, 8, kRun); want(same(d, 8), "same size: every page back"); d.keep(6); }
  { srv::Disk d(b, 12, kPage, 8, kRun); want(size() == 12 && same(d, 8), "grown: every page back"); fill(d, 11); d.read_page(11); d.keep(7); }
  want(srv::Disk::kept_check(b, kRun, kPage, 60, &n, &why) == 7 && n == 12, "the grown file is kept");
  { srv::Disk d(b, 3, kPage, 12, kRun); want(size() == 3 && same(d, 3), "cut: the first pages back"); d.keep(8); }
  want(srv::Disk::kept_check(b, kRun, kPage, 60, &n, &why) == 8 && n == 3, "the cut file is kept");
  {
    srv::Disk d(b, 3, kPage, 3, kRun);
    std::FILE* f = std::fopen((b + ".spill").c_str(), "r+b");  // one byte of page 1 changed behind its back
    std::fseek(f, kPage + 100, SEEK_SET), std::fputc(0xff, f), std::fclose(f);
    want(d.read_page(0) && !d.read_page(1) && d.read_page(2), "a damaged page is reported, the others still read");
    fill(d, 1);
    want(d.read_page(1), "and can be written again");
  }
  want(size() == -1, "without keep the file goes");
  return bad != 0;
}
