// Rank 0 as a server: the front end's socket, the sessions and their caches, and the scheduler that decides what the next step does.
// A request whose prompt starts with a session's text continues that session, so only the new part is computed. Idle sessions stay in the
// cache pool, then on the SSD, and are dropped last, the least recently used first (evict.h).
// Everything here runs on rank 0 alone; whatever touches the model or the ring is sent to the other ranks first (cmd.h).
// The wire format is in protocol.h; the upstream engine's description in docs/upstream/serving.md.
#pragma once
#include <cstddef>
#include <string>

#include "comm/ring.h"
#include "model/model.h"
#include "server/cmd.h"
#include "server/disk.h"

namespace srv {

struct ServeOptions {
  std::string socket;          // the front-end's socket (mode 0600)
  std::string name = "glm-5.4";
  std::string image_dir;       // the front-end's encoded images (image.h); "": requests with images are refused
  int max_ctx = 65536;         // positions a session may reach (prompt + output), at most
  int chunk = 8192;            // rows a prefill command (the model chunks within it by Options::prefill_rows)
  int slots = 4;               // sessions decoding together, a row each per step, at most kMaxSess
  int slice = 64;              // time-slicing: while more requests decode than `slots`, turns of this many tokens
  int grow = 1024;             // positions a session's pages are given beyond what it needs now (fewer moves)
  // Kept sessions: a planned stop (SIGTERM) spills the sessions in the pool to the disk tier, the most recently
  // used first, up to keep_bytes (0: nothing kept), and writes their histories to keep_index; the next start
  // takes them back when every rank reused that stop's files (kept_gen, main.cpp). Unused for keep_age_s: dropped.
  std::string keep_index;
  size_t keep_bytes = 0;
  double keep_age_s = 7 * 86400.0;
  uint64_t kept_gen = 0;
  uint64_t run_id = 0;
};

// Serves until SIGINT / SIGTERM, then stops the other ranks (kCmdStop). Rank 0 only; disk may be null (no tier).
int serve(model::Model& m, comm::Ring& ring, Watchdog& wd, Disk* disk, const ServeOptions& o);

}  // namespace srv
