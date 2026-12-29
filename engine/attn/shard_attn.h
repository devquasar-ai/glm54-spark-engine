// Attention over a KV cache split between the four ranks: the part that makes 512K tokens fit (docs/HOW-IT-WORKS.md).
// Rank k holds the entries of positions p with p % 4 == k, at local index p / 4. Every rank computes all 64 heads over the keys
// it holds; the partial means and weights go to the rank that owns the head (comm::alltoall_rows), which merges them.
// In the second run of layers 26-53 a row attends to two banks in one softmax: the first run's cache at its top 2,048 keys, and
// its own cache over the last kWindow positions (a position in both counts twice, as in the original model).
#pragma once
#include "attn/attn.h"

namespace glm {

inline constexpr int kWindow = 128;            // loop_swa_window
inline constexpr int kHeadsAllRanks = kHeads * kTP;  // 64
inline constexpr int kShardMaxKeys = kTopK + kWindow;  // worst case: one rank holds every selected key
// An NVFP4 entry (vLLM's nvfp4_ds_mla row): 512 e2m1 latent values (value 2i in byte i's low nibble), 64 e4m3
// k_rope values unscaled at 256, 32 e4m3 scales at 320 (block s of 16 values at 320 + 8 (s % 4) + s / 4).
// Encoder: scale = amax / 6 rounded to e4m3 and at least 2^-6 (a normal, which the kernels' widening needs).
inline constexpr int kEntryNvfp4 = 352, kEntryBf16 = kLat * 2;
constexpr int entry_bytes(bool q4) { return q4 ? kEntryNvfp4 : kEntryBf16; }

struct ShardCache {
  uint8_t* kv = nullptr;   // entry i of slot s at (s * slot_stride + i) * entry_bytes; i = p / 4
  size_t slot_stride = 0;  // entries
  int ring = 0;            // > 0: entry (p / 4) % ring (a window bank: ring >= kWindow / 4 + the step's rows)
};

// src [rows][576] bf16 (attn_prep's entry) -> this rank's cache, the rows with pos % 4 == rank.
void shard_write(const uint16_t* src, const int* pos, const int* slot, int rows, int rank, bool q4, ShardCache c,
                 cudaStream_t s, bool pdl = false);

// The same for the index keys: src [rows][128] bf16 -> entry p / 4 of the slot (BF16 keys).
void shard_write_key(const uint16_t* src, const int* pos, const int* slot, int rows, int rank, IdxCache c, cudaStream_t s,
                     bool pdl = false);

// The keys each row reads on this rank: from topk [rows][2048] ascending positions (rows with pos < 2048: all of
// 0..pos), then with `window` the positions max(0, pos - 127)..pos. keys [rows][kShardMaxKeys]: p / 4, bit 31 for the
// window bank; n [rows]. The same for every layer that shares a top-k.
void shard_keys(const int* topk, const int* pos, int rows, int rank, bool window, uint32_t* keys, int* n, cudaStream_t s,
                bool pdl = false);

// The same lists straight from the split indexer: cand / cand_key [rows][4][2048], every rank's index_select(lo 0, hi
// index_owner(rank)) candidates gathered in rank order. rank -1 (a prefill chunk's gathered cache, positions in order):
// every key of the row, as positions.
void index_merge_own(const int* cand, const uint32_t* cand_key, const int* pos, int rows, int rank, bool window,
                     uint32_t* keys, int* n, cudaStream_t s, bool pdl = false);

// q_lat [rows][64][512] and qr [rows][64][64] bf16 (q_b's rope dims 192..255, before RoPE): all ranks' heads.
// -> v bf16 [4][rows][16][512] (by the head's rank: alltoall_rows' quarters), the mean over this rank's keys, and
// ml f32 [4][rows][16][2]: the max score and sum of exp(score - max) (0: no keys).
struct ShardScratch {
  float* o = nullptr;   // [rows][4][splits][16][512]
  float* ml = nullptr;  // [rows][4][splits][16][2]
  int splits = 12;  // measured on GB10: best or equal at 1, 2 and 4 rows
  // true: this rank's 16 heads only, over a replicated cache (keys: positions): q_lat [rows][16][512], qr [rows][16][64];
  // v [rows][16][512] is then the attention's output and ml is scratch
  bool own_heads = false;
};
void shard_attn(const uint16_t* q_lat, const uint16_t* qr, const int* pos, const int* slot, const uint32_t* rope, bool q4,
                ShardCache a, ShardCache window, const uint32_t* keys, const int* n, int rows, ShardScratch sc, uint16_t* v,
                float* ml, cudaStream_t s, bool pdl = false, const int* rr = nullptr);  // rr: as PrepArgs::rr

// After the all-to-all: v [4][rows][16][512], ml [4][rows][16][2] (by source rank) -> out bf16 [rows][16][512]
void shard_merge(const uint16_t* v, const float* ml, int rows, uint16_t* out, cudaStream_t s, bool pdl = false);

}  // namespace glm
