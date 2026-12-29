// Which conversation leaves the SSD when a spill needs room there (Server::evict in serve.cpp). Kept apart from the
// server so that it can be tested without a GPU: tests/evict_test.cpp.
#pragma once
#include <cstdint>
#include <set>

namespace srv {

// The least recently used session with pages on the SSD, or sessions.end(). `sessions` maps an id to a struct with
// `disk` (its pages there) and `used` (LRU clock). Those in `keep` are never chosen: the caller is about to read them
// back. A session being read back is often the oldest one there, because its clock only moves once it is in memory.
template <class Map>
typename Map::iterator oldest_on_disk(Map& sessions, const std::set<uint64_t>& keep) {
  auto oldest = sessions.end();
  for (auto it = sessions.begin(); it != sessions.end(); ++it) {
    if (it->second.disk.empty() || keep.count(it->first)) continue;
    if (oldest == sessions.end() || it->second.used < oldest->second.used) oldest = it;
  }
  return oldest;
}

}  // namespace srv
