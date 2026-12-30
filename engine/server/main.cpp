// glm54_rank: the engine's program. The same program with the same options runs on each of the four Sparks (tools/glm54.sh starts
// them). Rank 0 answers the front end (glm54front) on a socket; ranks 1-3 follow its commands (cmd.h).
//
//   glm54_rank [--fleet FILE] [--rank R] --mode serve [options]
//
// Order of a start: read the options, compare them over the ring (all ranks must agree), load the weights, allocate the prefill
// buffers, size the cache pool from the memory left, open the SSD files, take back kept sessions, serve or follow.
//
// The defaults below are the program's; the ones in brackets [] are what tools/glm54.sh passes, where it differs.
//
// Weights   --weights PATH   "%d" is the rank; "fleet" (default): the fleet file's RANK<r>_WEIGHTS
//           --synthetic      random weights, no file (--pools N, --seed S); --fill-experts: random experts for a file without them
// Serving   --socket PATH    /tmp/glm54-engine.sock
//           --image-dir DIR  the front end's encoded images (image.h)
//           --max-ctx N      262144 [524288]: positions a session may reach
//           --slots N        16: sessions in one decode step;  --slice N  64: tokens a turn when more than that are waiting
//           --chunk N        4096: rows of a prefill command
//           --grow N         1024: positions a session's pages get beyond its need, so that it moves less often
//           --splits N       16: how attention splits its sums; one value at every row count, so that a session's tokens do not
//                            depend on who shares its steps
//           --name NAME      glm-5.4
//           --step-timeout S 120: a step or chunk that takes longer ends the process (the watchdog)
//           --index-scratch-mib N  512: memory for the scores of prefill's key search
// Cache     --page N         1024: positions a page. The pool is as large as the memory left after weights and prefill buffers allows on
//                            the fullest rank, all ranks alike. CPU and GPU share one memory on a Spark, so each rank offers the
//                            smaller of free device memory and MemAvailable, less:
//           --margin-gib, --worker-margin-gib   8 [4]: left for the system on rank 0 / on the others
//           --device-margin-gib 1: left for what CUDA allocates after the pool
//           --min-free-gib   8 [5]: no start when a rank would have less than this, plus a page, left
//           --kv-gib         a cap (default: none);  --no-reclaim: do not push file cache out of memory for the pool
//                            CUDA takes free pages only, never the page cache: the weight file's cached pages are dropped before
//                            the load, and other programs' file cache makes the pool smaller. Each rank holds a quarter of a session's
//                            cache, about 10.8 KB a token (512K tokens: 5.3 GiB a rank).
// SSD       --disk-dir DIR   (default: the fleet file's RANK<r>_SPILL); files rank<r>[.TAG].spill (--disk-tag TAG)
//           --disk-gib N     32 [64]: idle sessions' space on each rank; 0: none. All ranks use the smallest offer
//           --disk-rank0-gib N  0 [64]: the cap on rank 0. A session needs its pages on all four, so 0 here turns the tier off
//           --disk-margin-gib N 32: free space that stays on the disk
//           --keep-gib N     0 [64]: a planned stop (SIGTERM) keeps up to this much of the sessions for the next start,
//           --keep-days N    7: but none that was unused for longer
// Drafts    --spec-drafts K  6 (at most 12): drafts a session a step at most; how many are checked is decided by model/spec.h with
//           --spec-cost C1,DROW  48,13: ms of a step's first row, and of each row more. --no-spec: no drafts, the same text
//           --no-lookup: no drafts looked up in the session's own text (lookup.h)
//           --spec-force N, --spec-oracle   tests only: always N drafts; an earlier identical request's tokens as drafts
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "comm/ring.h"
#include "comm/ring_config.h"
#include "common/check.h"
#include "model/model.h"
#include "server/cmd.h"
#include "server/disk.h"
#include "server/keepfile.h"
#include "server/protocol.h"
#include "server/serve.h"
#include "weights/glw.h"
#include "weights/loader.h"

using namespace srv;

namespace {

constexpr double kGiB = 1073741824.0;

std::string expand(const std::string& p) {
  const char* h = std::getenv("HOME");
  return p.rfind("~/", 0) == 0 && h ? std::string(h) + p.substr(1) : p;
}

size_t meminfo(const char* key) {  // /proc/meminfo's key, bytes
  FILE* f = std::fopen("/proc/meminfo", "r");
  if (!f) return 0;
  char line[256];
  size_t kb = 0;
  const size_t kl = std::strlen(key);
  while (std::fgets(line, sizeof line, f))
    if (std::strncmp(line, key, kl) == 0 && line[kl] == ':') {
      kb = std::strtoull(line + kl + 1, nullptr, 10);
      break;
    }
  std::fclose(f);
  return kb << 10;
}

// The rank file's pages in the page cache dropped before the load (posix_fadvise DONTNEED, no root needed): a copy
// of the file leaves up to its whole size cached (24 and 16.5 GiB on ranks 1 and 2 on 2026-10-14), memory CUDA's
// free count does not see; the loader reads with O_DIRECT, so the cached pages serve nothing.
void drop_cache(const std::string& path, int rk) {
  const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return;  // the loader reports a missing file
  const size_t before = meminfo("MemFree");
  const int e = posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
  close(fd);
  std::printf("rank %d: the rank file's page cache dropped%s: MemFree %.2f -> %.2f GiB\n", rk, e ? " (failed)" : "",
              before / 1073741824.0, meminfo("MemFree") / 1073741824.0);
}

struct Args {
  int rank = -1;
  std::string fleet, mode, weights = "fleet", socket = fe::kDefaultSocket, name = "glm-5.4", image_dir;
  bool synthetic = false;
  int pools = 16;
  uint64_t seed = 1;
  int max_ctx = 262144, page = 1024, slots = 16, slice = 64, chunk = 4096, splits = 16, grow = 1024;
  double kv_gib = 1e9, margin_gib = 8, worker_margin_gib = 8, min_free_gib = 8;
  double disk_gib = 32, disk_margin_gib = 32, disk_rank0_gib = 0, keep_gib = 0, keep_days = 7;
  std::string disk_dir, disk_tag;
  int step_timeout = 120;
  int index_scratch_mib = 512;  // the prefill indexer's score scratch (Options::index_scratch)
  double device_margin_gib = 1;  // what the pool leaves for CUDA's own allocations after it (device and MemAvailable)
  bool reclaim = true;  // --no-reclaim: no anonymous memory touched to reclaim the page cache before the pool
  bool spec = true;
  int spec_drafts = 6, spec_force = 0;
  bool spec_oracle = false;
  float spec_c1 = 48.f, spec_drow = 13.f;
};

// What a kept session's caches depend on: this binary's bytes, the weights (path, size, time), the synthetic
// experts' options, and the geometry. A start whose id differs from the stop's starts clean.
uint64_t run_id(const Args& a, const std::string& weights, size_t pos_bytes) {
  uint64_t h = keepfile::fnv("glm54 kept sessions", 20);
  const int fd = open("/proc/self/exe", O_RDONLY | O_CLOEXEC);
  if (fd < 0) die("run id: /proc/self/exe: %s", std::strerror(errno));
  std::vector<uint8_t> buf(1 << 20);
  for (ssize_t r; (r = read(fd, buf.data(), buf.size())) > 0;) h = keepfile::fnv(buf.data(), (size_t)r, h);
  close(fd);
  struct stat s{};
  const int64_t v[3] = {stat(weights.c_str(), &s) == 0 ? (int64_t)s.st_size : -1, (int64_t)s.st_mtim.tv_sec,
                        (int64_t)s.st_mtim.tv_nsec};
  h = keepfile::fnv(weights.data(), weights.size(), h);
  h = keepfile::fnv(v, sizeof v, h);
  const int64_t o[] = {a.synthetic, 0, a.pools, (int64_t)a.seed, a.page, (int64_t)pos_bytes};
  return keepfile::fnv(o, sizeof o, h);
}

// The command line; a wrong option ends the program. Also sets g_spec, the drafts' settings (cmd.h).
Args parse_args(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string s = argv[i];
    auto val = [&]() -> std::string {
      if (i + 1 >= argc) die("%s needs a value", s.c_str());
      return argv[++i];
    };
    if (s == "--rank") a.rank = std::stoi(val());
    else if (s == "--fleet") a.fleet = val();
    else if (s == "--mode") a.mode = val();
    else if (s == "--weights") a.weights = val();
    else if (s == "--synthetic") a.synthetic = true;
    else if (s == "--pools") a.pools = std::stoi(val());
    else if (s == "--seed") a.seed = std::stoull(val());
    else if (s == "--socket") a.socket = val();
    else if (s == "--image-dir") a.image_dir = val();
    else if (s == "--name") a.name = val();
    else if (s == "--max-ctx") a.max_ctx = std::stoi(val());
    else if (s == "--page") a.page = std::stoi(val());
    else if (s == "--slots") a.slots = std::stoi(val());
    else if (s == "--slice") a.slice = std::stoi(val());
    else if (s == "--chunk") a.chunk = std::stoi(val());
    else if (s == "--splits") a.splits = std::stoi(val());
    else if (s == "--grow") a.grow = std::stoi(val());
    else if (s == "--kv-gib") a.kv_gib = std::atof(val().c_str());
    else if (s == "--margin-gib") a.margin_gib = std::atof(val().c_str());
    else if (s == "--worker-margin-gib") a.worker_margin_gib = std::atof(val().c_str());
    else if (s == "--min-free-gib") a.min_free_gib = std::atof(val().c_str());
    else if (s == "--device-margin-gib") a.device_margin_gib = std::atof(val().c_str());
    else if (s == "--no-reclaim") a.reclaim = false;
    else if (s == "--disk-gib") a.disk_gib = std::atof(val().c_str());
    else if (s == "--disk-margin-gib") a.disk_margin_gib = std::atof(val().c_str());
    else if (s == "--disk-rank0-gib") a.disk_rank0_gib = std::atof(val().c_str());
    else if (s == "--disk-dir") a.disk_dir = val();
    else if (s == "--disk-tag") a.disk_tag = val();
    else if (s == "--keep-gib") a.keep_gib = std::atof(val().c_str());
    else if (s == "--keep-days") a.keep_days = std::atof(val().c_str());
    else if (s == "--step-timeout") a.step_timeout = std::stoi(val());
    else if (s == "--index-scratch-mib") a.index_scratch_mib = std::stoi(val());
    else if (s == "--no-spec") a.spec = false;
    else if (s == "--spec-drafts") a.spec_drafts = std::stoi(val());
    else if (s == "--spec-force") a.spec_force = std::stoi(val());
    else if (s == "--no-lookup") g_spec.lookup = false;
    else if (s == "--spec-oracle") a.spec_oracle = true;
    else if (s == "--spec-cost") {
      const std::string v = val();
      if (std::sscanf(v.c_str(), "%f,%f", &a.spec_c1, &a.spec_drow) != 2 || !(a.spec_c1 > 0) || !(a.spec_drow > 0))
        die("--spec-cost C1,DROW (ms, both > 0)");
    }
    else die("unknown option %s (the header of engine/server/main.cpp lists them)", s.c_str());
  }
  if (a.mode != "serve") die("glm54_rank: --mode serve");
  if (a.page < 256 || a.page % 256) die("--page: a multiple of 256");
  if (a.chunk < 16 || a.chunk > model::kMaxChunk || a.chunk % 16) die("--chunk: 16 .. %d, a multiple of 16", model::kMaxChunk);
  if (a.disk_tag.size() > 32 || a.disk_tag.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_-") != std::string::npos)
    die("--disk-tag: at most 32 of a-z, 0-9, _ and -");
  if (a.keep_gib < 0 || !(a.keep_days > 0)) die("--keep-gib must be >= 0 and --keep-days > 0");
  if (a.min_free_gib < 0 || a.disk_margin_gib < 0 || a.disk_rank0_gib < 0) die("--min-free-gib, --disk-margin-gib, --disk-rank0-gib: >= 0");
  if (a.spec_drafts < 1 || a.spec_drafts > model::kMaxDrafts) die("--spec-drafts: 1 .. %d", model::kMaxDrafts);
  if (!a.spec) a.spec_drafts = 0;
  if (a.spec && a.splits == 0) die("--splits 0 (split-K by row count) with drafts: verify steps need a fixed split-K");
  if (a.spec_force < 0 || a.spec_force > a.spec_drafts) die("--spec-force: 0 .. --spec-drafts");
  g_spec.kmax = a.spec_drafts, g_spec.cost.c1 = a.spec_c1, g_spec.cost.drow = a.spec_drow, g_spec.force = a.spec_force;
  g_spec.oracle = a.spec_oracle && a.spec;
  return a;
}

struct Weights {
  std::unique_ptr<glw::WeightFile> file;  // holds the GPU memory the model reads: lives as long as the model
  std::string path = "synthetic";
  double gib = 0;  // the rank file's weights with its reserved experts at their reserved size
};

// 1. The weights, from the rank's file or synthetic, and the prefill buffers.
Weights load_weights(const Args& a, comm::Ring& ring, model::Model& m) {
  const int rk = ring.rank();
  const comm::Fleet& fl = comm::fleet(a.fleet);
  Weights w;
  if (a.synthetic) {
    model::SynthOptions so;
    so.seed = a.seed, so.expert_pools = a.pools;
    m.bind_synthetic(so, ring);
  } else {
    char path[1024];
    if (a.weights == "fleet") std::snprintf(path, sizeof path, "%s", comm::fleet_path(fl.rank[rk].weights, rk).c_str());
    else std::snprintf(path, sizeof path, expand(a.weights).c_str(), rk);
    w.path = path;
    drop_cache(w.path, rk);  // the file's page cache (a copy leaves it; the loader reads with O_DIRECT)
    w.file = std::make_unique<glw::WeightFile>(w.path, rk, model::kRanks);
    for (const glw::DeviceTensor& t : w.file->tensors()) w.gib += (t.reserved() ? t.reserve_bytes : t.bytes) / kGiB;
    w.file->load();
    m.bind(*w.file, ring);
  }
  m.prefill_init();
  CUDA_CHECK(cudaDeviceSynchronize());
  return w;
}

// The memory guard: every rank's MemAvailable after the weights and the prefill buffers;
// all stop when one has less than --min-free-gib and one page left (the pool could not be had without going under)
void memory_guard(const Args& a, comm::Ring& ring, const model::Model& m) {
  const int rk = ring.rank();
  const size_t pos_bytes0 = m.cache_pos_bytes();
  size_t df = 0, dt = 0;
  CUDA_CHECK(cudaMemGetInfo(&df, &dt));
  const double mine[2] = {df / kGiB, meminfo("MemAvailable") / kGiB};
  double all[4][2];
  ring.allgather_host(mine, all, sizeof mine);
  const double need = a.min_free_gib + (double)pos_bytes0 * a.page / kGiB;
  bool ok = true;
  const double need_dev = a.device_margin_gib + (double)pos_bytes0 * a.page / kGiB;  // CUDA: free pages only
  for (const auto& r : all) ok = ok && r[1] >= need && r[0] >= need_dev;
  if (rk == 0)
    std::printf("memory after the weights and the prefill buffers (chunk %d, index scratch %d MiB), free device / "
                "MemAvailable, ranks 0-3: %.2f / %.2f, %.2f / %.2f, %.2f / %.2f, %.2f / %.2f GiB; the guard: %.2f / "
                "%.2f GiB (--device-margin-gib %.1f, --min-free-gib %.1f, each and a page)\n",
                a.chunk, a.index_scratch_mib, all[0][0], all[0][1], all[1][0], all[1][1], all[2][0], all[2][1],
                all[3][0], all[3][1], need_dev, need, a.device_margin_gib, a.min_free_gib);
  if (!ok)
    die("rank %d: the memory guard: a rank has less than %.2f GiB available or %.2f GiB free device memory after "
        "the weights (free device / MemAvailable, ranks 0-3: %.2f / %.2f, %.2f / %.2f, %.2f / %.2f, %.2f / %.2f GiB)",
        rk, need, need_dev, all[0][0], all[0][1], all[1][0], all[1][1], all[2][0], all[2][1], all[3][0], all[3][1]);
}

// 2. The SSD tier, all ranks the same size: opened over the files of the last planned stop when every rank still has them (*kept_gen is
// then that stop's number, else 0), otherwise empty. Null: no tier. `base`: the rank's files without their endings; `id`: run_id().
std::unique_ptr<Disk> open_disk(const Args& a, comm::Ring& ring, const std::string& base, uint64_t id, size_t page_bytes, uint64_t* kept_gen) {
  const int rk = ring.rank();
  std::unique_ptr<Disk> disk;
  *kept_gen = 0;
  if (a.disk_gib <= 0) return disk;
  std::error_code ec;
  std::filesystem::create_directories(a.disk_dir, ec);
  chmod(a.disk_dir.c_str(), 0700);
  struct statvfs v{};
  uint64_t fr = statvfs(a.disk_dir.c_str(), &v) == 0 ? (uint64_t)v.f_bavail * v.f_frsize : 0;
  struct stat st{};
  if (stat((base + ".spill").c_str(), &st) == 0) fr += (uint64_t)st.st_size;  // its own file counts as free
  const uint64_t margin = (uint64_t)(a.disk_margin_gib * kGiB);
  std::string why;
  int kpages = 0;
  const uint64_t gen = a.keep_gib > 0 ? Disk::kept_check(base, id, page_bytes, a.keep_days * 86400, &kpages, &why) : 0;
  if (!why.empty()) std::printf("rank %d: kept sessions: none reused (%s)\n", rk, why.c_str());
  const double cap_gib = rk == 0 ? std::min(a.disk_gib, a.disk_rank0_gib) : a.disk_gib;  // rank 0's data disk
  const uint64_t mine[3] = {std::min<uint64_t>((uint64_t)(cap_gib * kGiB), fr > margin ? fr - margin : 0) / page_bytes,
                            gen, (uint64_t)kpages};
  uint64_t all[4][3];
  ring.allgather_host(mine, all, sizeof mine);
  uint64_t pages = mine[0];
  bool reuse = gen != 0;
  for (const auto& x : all) pages = std::min(pages, x[0]), reuse = reuse && x[1] == gen && x[2] == (uint64_t)kpages;
  reuse = reuse && kpages > 0 && pages > 0;  // of another size: cut or grown, sessions past the new end are dropped
  if (pages > 0) {
    disk = std::make_unique<Disk>(base, (int)pages, page_bytes, reuse ? kpages : 0, id);
    *kept_gen = reuse ? gen : 0;
  } else {
    unlink((base + ".index").c_str());
    unlink((base + ".spill").c_str());
  }
  if (rk == 0)
    std::printf("disk tier: %llu pages, %.1f GiB a rank in %s (offers, ranks 0-3: %llu %llu %llu %llu pages; rank 0 at "
                "most --disk-rank0-gib %.1f, every rank its free space less %.1f GiB); kept sessions: %s\n",
                (unsigned long long)pages, pages * (double)page_bytes / kGiB, base.c_str(), (unsigned long long)all[0][0],
                (unsigned long long)all[1][0], (unsigned long long)all[2][0], (unsigned long long)all[3][0],
                a.disk_rank0_gib, a.disk_margin_gib,
                reuse ? "the files of the last planned stop are reused" : "none, a clean start");
  return disk;
}

// 3. The cache pool: every rank says how much memory it can give, the smallest offer is taken by all.
void size_pool(const Args& a, comm::Ring& ring, model::Model& m, const Weights& w) {
  const int rk = ring.rank();
  const size_t pos_bytes = m.cache_pos_bytes(), page_bytes = pos_bytes * (size_t)a.page;
  size_t dfree = 0, dtotal = 0;
  const size_t margin = (size_t)(std::max(rk == 0 ? a.margin_gib : a.worker_margin_gib, a.min_free_gib) * kGiB);
  const size_t dmargin = (size_t)(a.device_margin_gib * kGiB);
  // The page cache of other files (another engine's, others' work) holds pages CUDA will not take; anonymous memory
  // makes the kernel reclaim it: touch all the pool wants (the kernel hands out its free pages first and reclaims the
  // cache only below its watermarks, so touching only the shortfall reclaims nothing), staying above the margin, and let
  // it go again just before the pool is allocated (--no-reclaim: not)
  double reclaimed = 0, dfree0 = 0;
  {
    CUDA_CHECK(cudaMemGetInfo(&dfree, &dtotal));
    dfree0 = dfree / kGiB;
    const size_t av = meminfo("MemAvailable");
    const size_t want = std::min<size_t>(av > margin + dmargin ? av - margin - dmargin : 0,
                                         (size_t)std::min(a.kv_gib * kGiB, 1e18)) + dmargin;
    if (a.reclaim && want > dfree) {
      std::vector<std::pair<void*, size_t>> held;
      size_t got = 0;
      const size_t piece = 256ull << 20, need = want;  // all of it: the free pages go first, then the cache
      while (got < need && meminfo("MemAvailable") > margin + piece) {
        void* p = mmap(nullptr, piece, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
        if (p == MAP_FAILED) break;
        held.emplace_back(p, piece), got += piece;
      }
      for (auto& h : held) munmap(h.first, h.second);
      reclaimed = got / kGiB;
      CUDA_CHECK(cudaMemGetInfo(&dfree, &dtotal));
    }
  }
  const size_t avail = meminfo("MemAvailable"), total = meminfo("MemTotal");
  const size_t offer = std::min(dfree > dmargin ? dfree - dmargin : 0, avail > margin + dmargin ? avail - margin - dmargin : 0);
  const double wgib = m.weight_bytes() / kGiB;
  const double mine[8] = {(double)offer, dfree / kGiB, avail / kGiB, wgib, w.gib, (double)m.file_expert_layers(),
                          dfree0, reclaimed};
  double all[4][8];
  ring.allgather_host(mine, all, sizeof mine);
  size_t pool = (size_t)std::min(a.kv_gib * kGiB, 1e18);
  for (const auto& r : all) pool = std::min(pool, (size_t)r[0]);
  const int pages = (int)std::min<size_t>(pool / page_bytes, model::kMaxPages);
  if (pages < 1) die("rank %d: no memory for the cache pool (offers: %.2f %.2f %.2f %.2f GiB)", rk, all[0][0] / kGiB,
                     all[1][0] / kGiB, all[2][0] / kGiB, all[3][0] / kGiB);
  m.resize_slots(pages);
  CUDA_CHECK(cudaDeviceSynchronize());
  double after[4][2];  // free device memory and MemAvailable once the pool is allocated: what the memory rule keeps
  {
    size_t df = 0, dt = 0;
    CUDA_CHECK(cudaMemGetInfo(&df, &dt));
    const double mine2[2] = {df / kGiB, meminfo("MemAvailable") / kGiB};
    ring.allgather_host(mine2, after, sizeof mine2);
  }
  if (rk == 0) {
    const int need = (a.max_ctx + a.page - 1) / a.page;  // a session of --max-ctx positions
    std::printf("cache pool: a session of %d positions (%d pages, %.2f GiB a rank) %s; free device / MemAvailable after "
                "the pool, ranks 0-3: %.2f / %.2f, %.2f / %.2f, %.2f / %.2f, %.2f / %.2f GiB\n",
                a.max_ctx, need, need * (double)page_bytes / kGiB, pages >= need ? "fits" : "does NOT fit (the context is capped by the pool)",
                after[0][0], after[0][1], after[1][0], after[1][1], after[2][0], after[2][1], after[3][0], after[3][1]);
    std::printf("cache pool: %d pages of %d positions = %d positions, %.2f GiB a rank (%zu B a position); free device / "
                "available host memory before it, ranks 0-3:",
                pages, a.page, pages * a.page, pages * (double)page_bytes / kGiB, pos_bytes);
    for (const auto& r : all) std::printf(" %.2f / %.2f (free device %.2f before %.2f GiB of anonymous memory reclaimed the page cache)", r[1], r[2], r[6], r[7]);
    std::printf(" GiB; the offer: min(free device less %.1f, MemAvailable less %.1f (rank 0) / %.1f GiB and %.1f)\n",
                a.device_margin_gib, a.margin_gib, a.worker_margin_gib, a.device_margin_gib);
    std::printf("weights: %s, %.2f GiB a rank bound (%d MoE layers' experts from the file); the file at its reserved "
                "size: %.2f GiB; MemTotal %.2f GiB\n",
                w.path.c_str(), wgib, m.file_expert_layers(), w.gib, total / kGiB);
    for (const auto& r : all)
      if (r[5] != all[0][5])  // a rank file filled and another not: the layer's experts differ by rank
        std::printf("weights: WARNING: the ranks' files differ in MoE layers with their experts from the file (ranks 0-3: "
                    "%.0f %.0f %.0f %.0f): the text is wrong\n", all[0][5], all[1][5], all[2][5], all[3][5]);
    std::printf("drafts: %s\n", a.spec ? ("up to " + std::to_string(a.spec_drafts) + " a session a step" +
                                           (a.spec_force ? ", forced to " + std::to_string(a.spec_force) : std::string()) +
                                           (a.spec_oracle ? ", oracle drafts for repeated requests" : "") +
                                           ", gate cost " +
                                           std::to_string(a.spec_c1) + " + " + std::to_string(a.spec_drow) + " ms a row").c_str()
                                        : "off (--no-spec)");
  }
}

}  // namespace

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  Args a = parse_args(argc, argv);
  const double t0 = now_s();
  CUDA_CHECK(cudaSetDevice(0));
  CUDA_CHECK(cudaFree(nullptr));
  comm::Options co;
  co.fleet = a.fleet;
  co.rank = a.rank;
  co.cap = 4 << 20;
  co.bootstrap_timeout_s = 300;
  comm::Ring ring(co);
  const int rk = ring.rank();
  a.rank = rk;
  const comm::Fleet& fl = comm::fleet(a.fleet);
  if (a.disk_dir.empty()) a.disk_dir = comm::fleet_path(fl.rank[rk].spill, rk);
  a.disk_dir = expand(a.disk_dir);

  // the model with a pool of one page for now: size_pool sets its real size once the weights are in
  model::Options mo;
  mo.max_ctx = a.max_ctx, mo.page = a.page, mo.slots = 1, mo.prefill_rows = a.chunk, mo.attn_splits = a.splits;
  mo.drafts = a.spec_drafts;
  mo.index_scratch = (size_t)a.index_scratch_mib << 20;
  model::Model m(rk, mo);
  const Weights w = load_weights(a, ring, m);
  memory_guard(a, ring, m);

  // the SSD tier before the pool: its staging page is pinned host memory, which the pool must leave
  const size_t pos_bytes = m.cache_pos_bytes(), page_bytes = pos_bytes * (size_t)a.page;
  const std::string base = a.disk_dir + "/rank" + std::to_string(rk) + (a.disk_tag.empty() ? "" : "." + a.disk_tag);
  const uint64_t id = run_id(a, w.path, pos_bytes);
  uint64_t kept_gen = 0;
  const std::unique_ptr<Disk> disk = open_disk(a, ring, base, id, page_bytes, &kept_gen);
  size_pool(a, ring, m, w);
  ring.barrier();
  pin_self(15);
  std::printf("rank %d: ready after %.1f s\n", rk, now_s() - t0);

  Watchdog wd(a.step_timeout, ring);
  if (rk != 0) {
    follow(m, ring, wd, disk.get());
    std::printf("rank %d: done\n", rk);
    return 0;
  }
  ServeOptions s;
  s.socket = a.socket, s.image_dir = a.image_dir, s.name = a.name, s.max_ctx = a.max_ctx, s.chunk = a.chunk, s.slots = a.slots, s.slice = a.slice;
  s.grow = a.grow;
  s.keep_index = a.disk_dir + "/server" + (a.disk_tag.empty() ? "" : "." + a.disk_tag) + ".index";
  s.keep_bytes = disk ? std::min<size_t>((size_t)disk->pages() * page_bytes, (size_t)(a.keep_gib * kGiB)) : 0;
  s.keep_age_s = a.keep_days * 86400;
  s.kept_gen = kept_gen;
  s.run_id = id;
  const int rc = serve(m, ring, wd, disk.get(), s);
  std::printf("rank 0: done\n");
  return rc;
}
