// The GLM-5.4 forward pass on one of the four Sparks ("rank" 0-3): weights, KV cache, decode steps and prompt processing.
// Built from the kernels in engine/attn and engine/experts and the ring exchanges in engine/comm. Used by the server
// (engine/server) and by the test programs engine/model/tools/ring54.cu (four Sparks) and local54.cu (one GPU).
//
// The model: 78 layers, of which 26-53 run twice (106 passes, config.h), 256 routed experts a layer of which 8 are used
// a token, plus the MTP layer (78) that drafts tokens. Weights and KV cache are NVFP4 (4 bits), activations bf16.
//
// What must stay true:
//  * Every rank makes the same calls in the same order with the same arguments. A rank that skips one leaves the others
//    waiting until the watchdog ends the process.
//  * The hidden state, the routing, the chosen keys and the sampled tokens are the same bits on all four ranks: sums over
//    the ranks are always taken in rank order.
//  * A row's result does not depend on the other rows of its step. That is why a verify step gives the tokens plain
//    decoding gives, and why several users can share a step.
//
// A decode step takes R <= 16 rows, each a (session slot, position, token). A session's rows are consecutive and ascend one
// position at a time; sessions have slots of their own. The step is one recorded CUDA graph per row count, queued one
// ahead of the host: a row's token may be -1 - j, row j of the previous step's sample, which the GPU fills in.
//
// Prefill (prompt processing) runs positions [a, a + M) of one slot through the same layers, up to 8192 rows at a time
// (Options::prefill_rows, 4096 as served). It leaves the cache the decode steps would have left, up to the order of sums.
//
// Drafts: the MTP layer has a cache of its own. Prefill fills it for the prompt; each decode step's draft pass 1 writes the
// entry of every row (the token after it and the row's final hidden state). A session's chain starts at its last row (in a
// verify step: its last accepted row) and drafts Batch::passes tokens; pass k > 1 runs on the MTP layer's own output.
// A verify step (Batch::spec) feeds a session's token and its drafts as consecutive rows. Each row is sampled as in any
// step, and drafts are accepted while each equals the sample of the row before it (SampleOut::accepted). The tokens given out are
// those samples, so the text is the same with and without drafts. Rows past the accepted ones leave cache entries past
// the session's end; the next step writes them again before any row reads them.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "comm/ring.h"
#include "model/config.h"
#include "weights/loader.h"

namespace glm::model {

inline constexpr int kTopLogprobs = 20;  // top logprobs a row, at most
inline constexpr int kMaxDrafts = 12;    // MTP draft passes a step (and drafts a verify step a session), at most
inline constexpr int kMaxPages = 65536;  // Options::slots with paged caches (Options::page), at most

// How a session's rows are sampled; every rank must pass the same.
struct Sampling {
  float temperature = 0.f;  // 0: greedy (ties to the lowest id)
  float top_p = 1.f;        // 1: off
  int32_t top_k = 0;        // 0: off
  int32_t n_top = 0;        // top logprobs a row, 0..kTopLogprobs
  uint64_t seed = 0;
};

struct SampleRow {
  int32_t token;
  float logprob;   // of token under softmax(logits / T) (T = 1 when greedy), before top-k / top-p
  float value;     // what won: the logit (greedy, top-k / top-p) or the Gumbel-perturbed logit / T
  uint32_t flags;  // 1: the kept candidates reached past the exactly known ones (top-k / top-p)
};
// One step's result in pinned memory, the same on every rank.
struct SampleOut {
  uint32_t seq;   // the step's number + 1, written last
  int32_t rows;
  int32_t n_top;  // the most top logprobs of any session's
  int32_t drafts;  // MTP draft passes run (Batch::passes)
  SampleRow row[kMaxRows];
  int32_t top_id[kMaxRows][kTopLogprobs];
  float top_lp[kMaxRows][kTopLogprobs];
  // Session s's chain starts at its row c = (its first row) + accepted[s]: row c's sample is the token after position
  // pos[c] (the bonus of a verify step), and draft[s][k], pass k + 1's greedy token, drafts position pos[c] + k + 2.
  int32_t draft[kMaxSess][kMaxDrafts];
  float lead[kMaxSess][kMaxDrafts];  // how far the draft's logit leads the runner-up's: its confidence (spec.h)
  // Session s's drafts accepted (Batch::spec: its rows after the first while each equals the row before it's sample),
  // or its rows - 1 (a plain step: every row's input is given); with no draft passes, -1.
  int32_t accepted[kMaxSess];
  uint32_t ctl;  // rank 0's control word as the step's sampler read it (Model::set_ctl), the same on every rank
};

// A step: R rows; row r is position pos[r] of the session in slot slot[r], fed tokens[r] (>= 0, or -1 - j: row j
// of the previous step's sample); sess[r] numbers the sessions in row order from 0, session k sampled by sp[k].
// Token ids from here on are image rows (server/image.h): no embedding of the vocabulary, rank 0 brings the row.
constexpr int32_t kImageId = 0x40000000;
// A prefill's rows in a session with images (docs/HOW-IT-WORKS.md, "Images")
struct ImageRows {
  const int32_t* c3 = nullptr;     // [M][3]: every row's (t, h, w) position for the RoPE, text rows' three alike
  const uint16_t* rows = nullptr;  // rank 0: the encoder's bf16 rows [images' rows][6144] of the call's image rows, in order
};
struct Batch {
  int R = 0, nsess = 1;
  int32_t tokens[kMaxRows] = {}, pos[kMaxRows] = {}, slot[kMaxRows] = {}, sess[kMaxRows] = {};
  int32_t delta[kMaxRows] = {};  // the row's position for the RoPE minus pos: 0, or less after an image
  Sampling sp[kMaxSess];
  uint32_t flags = 0;
  // 1: a verify step: each session's rows after its first feed the drafts of the step before, accepted while each
  // equals the sample of the row before it (SampleOut::accepted); the chain starts at the last accepted row.
  int spec = 0;
  // MTP draft passes after the sample, -1: Options::drafts; 0 .. Options::drafts (0: no MTP work: the MTP cache
  // entries of the step's rows are not written). One CUDA graph per (rows, sessions, passes).
  int passes = -1;
};
enum : uint32_t {
  kFlagLogits = 1,  // eager: all-gather the f32 logits; rank 0 hands them to Sink::logits
  kFlagDump = 2,    // eager: rank 0 hands each layer's residual output to Sink::tensor
  kFlagMtpLogits = 4,  // eager: the first draft pass's logits too (Sink::logits with mtp = true)
};
// Rank 0's view into an eager step or chunk.
struct Sink {
  virtual ~Sink() = default;
  // rows R of row_bytes: the tensor `name` of layer L ("hidden": the residual after layer L, bf16; L = -1:
  // "final": after the final norm). pos: the rows' positions.
  virtual void tensor(int L, const char* name, const int32_t* pos, int R, const void* data, size_t row_bytes) {}
  virtual void logits(const int32_t* pos, int R, const float* full, bool mtp) {}  // [R][kVocab] f32
};

// The decode step's exact speed levers (docs/upstream/engine.md, "Closing the decode gap"): each changes how the step runs,
// never what it computes (the same bits). Options::tune, Model::set_tune.
enum Tune : uint32_t {
  kTuneNone = 0,
  kTuneRoute = 1u << 0,  // the routing inside the expert kernels (no route() launch)
  kTunePost = 1u << 1,   // the experts' down kernel posts its partials to the ring itself (the all-reduce: consumer half)
  kTuneIw = 1u << 2,     // full layers: the indexer's head weights in the x-projection's launch (attn's GemvIw)
  // 1u << 3 was the FP8 base engine's kTuneOproj (o_proj posting its FP8 partials, oproj.cu): FP8-only, removed; the bit is ignored
  kTuneOprojRemoved = 1u << 3,
  kTuneArRow = 1u << 4,  // the fused all-reduces with one block a row (comm::glm slices = 1)
  kTunePfGemm = 1u << 5,    // prefill: the projections as attn's gemm() (INT4 through a BF16 scratch), not 16-row GEMVs
  kTunePfRouter = 1u << 6,  // prefill: the BF16 router as attn's gemm_bf16(), not 16-row GEMV launches
  // prefill: a chunk's rows in Options::prefill_pieces pieces, each piece's collectives on a stream of their own
  // while the next piece computes (prefill.cu, docs/upstream/engine.md "Prefill overlap")
  kTunePfOverlap = 1u << 7,
  // prefill: sparse_attn's pipelined unsplit kernel (attn's k_attn_pf; off: k_attn at one split; the same bits)
  kTunePfAttn = 1u << 8,
  // decode: the BF16 shared expert inside the routed expert kernels (gx::SharedW::bgu, bd; its gate/up tasks in k_up,
  // its down in k_down, ys written there), not two GEMV launches before them; the GEMVs' bits (docs/upstream/engine.md,
  // "Tuning"). Needs kBF16T shared weights. GLM-5.4's shared experts are NVFP4, so it has no effect here.
  kTuneShFused = 1u << 9,
  // decode: the routed gate/up kernel loads its next task's first blocks under the current task's epilogue
  // (gx::DecodeCfg::xpf; the same bits)
  kTuneUpXpf = 1u << 10,
  // NOT a speed lever and never in the default: it CHANGES OUTPUTS. The MoE layer's combine in transformers' order,
  // the engine's before 2026-10-14: the routed and the shared expert's partials all-reduced separately and
  // y = bf16(bf16(sum yr) + bf16(sum ys)) (comm::glm::allreduce2_add_norm; prefill two reduce-scatters, ops::add_rows
  // with two inputs). Off (the contract, docs/upstream/DESIGN.md): the shared expert's f32 partial joins the routed
  // experts' f32 sum after them (gx::DecodeCfg::ysum; prefill comm::reduce_scatter_rows_f32_sum2), one all-reduce,
  // rounded once to bf16 (docs/upstream/engine.md § 9.1). Nothing here sets it.
  kTuneMoeBf16Combine = 1u << 11,
  // NOT a speed lever and never in the default: it CHANGES OUTPUTS. Every sublayer's residual add with the sum
  // rounded first, h = bf16(res + bf16(sum)), the engine's before 2026-10-14 (decode's add-norm collectives'
  // round2, prefill's ops::add_rows round2). Off (the contract, the one-rounding rule): h = bf16(f32(res) + sum), one rounding
  // (docs/upstream/engine.md § 9.1). With kTuneMoeBf16Combine also on: the outputs of the engine before 5087b2f bit for bit.
  kTuneResRound2 = 1u << 12,
  kTuneOutputBits = kTuneMoeBf16Combine | kTuneResRound2,  // the output-changing bits
  kTuneDefault =
      kTuneRoute | kTunePost | kTuneIw | kTuneArRow | kTunePfGemm | kTunePfRouter | kTunePfOverlap | kTunePfAttn |
      kTuneShFused | kTuneUpXpf,
  kTuneAll = 0xffffffffu & ~kTuneOutputBits,  // every exact lever
};

struct Options {
  uint32_t tune = kTuneDefault;  // the levers on (Tune bits)
  int max_ctx = 65536;   // positions a slot's caches hold (<= the RoPE table's 1,048,576)
  int slots = 1;         // session slots: each one a whole cache of max_ctx positions
  // Positions from one slot's caches to the next (0: max_ctx, a whole cache a slot). With page < max_ctx the caches
  // are a pool of `slots` pages (at most kMaxPages) of `page` positions: a session in slot s runs on into pages
  // s + 1, s + 2, ... as far as its positions go (position p of slot s is pool position s * page + p), so a server
  // gives each session a run of pages of its own (engine/server, docs/upstream/serving.md).
  int page = 0;
  bool fp8_index_keys = false;  // must stay false: the split indexer has BF16 keys only. The indexer keys as e4m3 + a scale (132 B), not BF16 (docs/upstream/attention.md)
  bool graphs = true;    // replay steps as one CUDA graph per row count (eager steps: flags, profile)
  bool pdl = true;       // programmatic dependent launch between the step's kernels
  bool l2pf = true;      // the paced L2 prefetch of the next weights during collectives and attention
  int drafts = 0;        // MTP draft passes after each step's sample, 0..kMaxDrafts (0: no MTP work at all); a
                         // step may run fewer (Batch::passes)
  bool draft_head_q4 = true;  // the draft passes read an NVFP4 copy of the head (134 MB a rank)
  int prefill_rows = 4096;  // rows a prefill chunk, at most (<= kMaxChunk)
  int prefill_pieces = 2;   // kTunePfOverlap: pieces a chunk (1-8), each of a multiple of 64 rows (2: measured best)
  int prefill_min_piece = 512;  // kTunePfOverlap: rows of a piece at least (chunks of fewer than twice that: one piece)
  int prefill_comm_blocks = 2;  // kTunePfOverlap: blocks of the overlapped reduce-scatters and all-gathers (1-16; more take the GPU from the compute)
  // the decode expert kernels' up variant (gx::DecodeCfg::up): 0, the default (docs/upstream/DESIGN.md's K order), or
  // gx::kUpPrefillOrder (6): decode = prefill bit for bit (docs/upstream/experts.md § 8.1)
  int moe_up = 0;
  int attn_splits = 0;   // sparse attention's split-K at decode (0: 16 up to 2 rows, 8 above)
  size_t index_scratch = 512ull << 20;  // the prefill indexer's score scratch, bytes
  // diagnostics (docs/upstream/engine.md § 11): prefill writes layer dump_ops_layer's intermediate tensors, every rank its own,
  // as raw files dump_ops_dir/r<rank>.<name>.bin (one chunk of one piece only; reads, never changes, a value)
  int dump_ops_layer = -1;
  std::string dump_ops_dir;
};

// Synthetic weights (no file) in the formats and layouts of a rank file, scaled so a forward stays finite.
// expert_pools distinct pools of 256 routed experts (1.27 GB each), a layer using pool i % n.
struct SynthOptions {
  uint64_t seed = 1;
  int expert_pools = 4;
  bool bf16_rowmajor = false;  // the BF16 projections row-major instead of kBF16T (the converter's default)
};

// Per-kernel-class timing of one eager step (Model::profile).
enum KClass : int {
  kKEmbed, kKXproj, kKAgX, kKPrep, kKQb, kKAgQ, kKIndex, kKUk, kKAttn, kKUv, kKOproj, kKAr1, kKMlp, kKAr2,
  kKHead, kKSample, kKMtp, kKShared, kKCand, kKAgHeads, kKA2a, kKLoop, kKClasses  // kKShared: the BF16 shared expert's two GEMVs (kKMlp: the rest)
};
const char* kclass_name(int c);
struct Profile {
  double ms[kKClasses] = {};          // summed over the step's layers
  double layer_ms[kCacheLayers] = {};  // each layer's span (main layers; kMtpLayer: the draft passes)
  double total_ms = 0;
};

class Model {
 public:
  // CUDA must be initialised. Allocates the caches and step buffers.
  Model(int rank, const Options& opt);
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  // Binds a loaded rank file (routed experts filled: every MoE layer's pool and descriptors) and the ring.
  void bind(glw::WeightFile& wf, comm::Ring& ring);
  // Synthetic weights instead (allocated here); every rank must pass the same options.
  void bind_synthetic(const SynthOptions& so, comm::Ring& ring);
  // Fill slot `slot`'s caches at positions [0, n) with hashed values (benches: a context without a prefill).
  void fill_cache(int slot, int n, uint64_t seed);

  // Queue a step without waiting for it; returns its number. Flags make it eager (it has finished on return).
  uint64_t launch(const Batch& b, Sink* sink = nullptr);
  // The same for one session: R rows at pos0 .. pos0 + R - 1 of `slot`.
  uint64_t launch(int R, int pos0, const int32_t* tokens, const Sampling& sp, int slot = 0, uint32_t flags = 0,
                  Sink* sink = nullptr);
  // Spin until step n's sample is in (valid until step n + 4 is launched).
  const SampleOut& wait(uint64_t n);

  // Prefill positions [a, a + M) of `slot` (tokens[0 .. M)), chunk by chunk. With sp the last row is sampled (and
  // the draft passes run on it): returns that step's number (wait() for it), else ~0. A prompt may come in several
  // calls, each starting where the one before ended. flags: kFlagLogits / kFlagDump / kFlagMtpLogits hand every row's
  // results to sink (the head over every row: slow).
  uint64_t prefill(int slot, int a, int M, const int32_t* tokens, const Sampling* sp = nullptr, uint32_t flags = 0,
                   Sink* sink = nullptr, const ImageRows* im = nullptr);
  // Forget slot's MTP pending row (a new sequence in the slot).
  void reset_slot(int slot);
  // The MTP layer teacher-forced (checks against the golden mtp/ data; eager, nothing published): rows [pos0, pos0 +
  // R) of slot (R <= 16), row r fed the main model's final normed hidden hid[r] (bf16 [R][6144]) and the token after
  // it, next[r]; writes the rows' MTP cache entries. draft1[r]: row r's pass-1 greedy draft (the token after
  // next[r]); chain[k] (k < passes - 1): passes 2.. chained from the last row. passes: 1 .. Options::drafts. With a
  // sink, rank 0 hands it pass 1's layer-78 output rows (Sink::tensor, L = 78, "hidden").
  void mtp_forced(int slot, int pos0, int R, const int32_t* next, const uint16_t* hid, int passes, int32_t* draft1,
                  int32_t* chain, Sink* sink = nullptr);

  // ---- serving (engine/server, docs/upstream/serving.md) ----
  // Rank 0's control word: every step's sampler reads it when it runs and hands it to every rank (SampleOut::ctl),
  // so that a decode loop running ahead of the host stops after the same step on all ranks (a cancel, a pause).
  void set_ctl(uint32_t v);
  // The prefill path's buffers now, not at the first prefill (a server sizes its cache pool after them).
  void prefill_init();
  // The caches again with `slots` slots (pages), contents zeroed: before anything is kept in them (drops the
  // captured graphs and every slot's MTP pending row). Every rank must make the same call.
  void resize_slots(int slots);
  // Bytes one position of a slot's caches takes on this rank: every layer's KV entry, the index keys (and scales).
  size_t cache_pos_bytes() const;
  // Positions [0, n) of slot src's caches to slot dst's (queued on the model's stream; the two ranges may overlap).
  void cache_copy(int dst, int src, int n);
  void set_prefill(int pieces, int comm_blocks);  // Options::prefill_pieces, prefill_comm_blocks from the next chunk on
  // Positions [a, a + n) of slot's caches to / from host memory (pinned for speed): cache by cache (layers 0-78's
  // KV, then the index keys, then their scales), each a block of `block` >= n positions starting at the block's
  // first position; cache_pos_bytes() * block bytes in all. Synchronous.
  void cache_get(int slot, int a, int n, void* host, int block) const;
  void cache_put(int slot, int a, int n, const void* host, int block);

  // The GPU time of step n (one of the last 4 launched; waits for it), and of the last prefill call.
  float gpu_ms(uint64_t n) const;
  float prefill_ms() const;
  // One eager step of R rows timed per kernel class (no PDL, an event between classes): the same work as the
  // graph, slower by the events.
  Profile profile(const Batch& b);
  Profile profile_prefill(int slot, int a, int M, const int32_t* tokens);  // the same for a prompt (in one piece)
  // Hashes of slot's caches at positions [0, n): KV of every layer, index keys, the MTP layer's (state checks).
  std::vector<uint64_t> cache_hashes(int slot, int n) const;
  // The final residual and normed hidden of the last step's or chunk's rows (host copies; checks).
  std::vector<uint16_t> last_hidden(int R) const;
  void drain();
  int file_expert_layers() const;  // MoE layers whose routed experts came from the file (the rest synthetic)
  double launch_us() const;  // the last launch's host time (us), not counting a wait for a free input slot
  int graph_count() const;
  int rank() const;
  const Options& options() const;
  size_t weight_bytes() const;  // the device bytes the bound weights take
  // The weight bytes a decode step reads on this rank with `experts` distinct routed experts a MoE layer (the
  // rows' union), without and with the MTP passes: the floor's numerator.
  double step_bytes(double experts, bool with_mtp = false) const;
  // Turn the paced L2 prefetch on or off (drops the captured graphs; Options::l2pf must have made its stream).
  void set_l2pf(bool on);
  // The prefetch windows' budgets (microseconds at one row; 0: that window off) and pace (GB/s); drops the graphs.
  struct Windows {
    float us[4] = {36.f, 0.f, 50.f, 36.f};  // before a layer, its x-projection's all-gather, its attention, o_proj's all-reduce
    float full = 16.f;                       // more for the attention of a pass that runs the indexer
    float row = 0.f;                         // more a further row for the two all-reduces
    float row3 = 4.f;                        // and for the attention's
    float gbps = 200.f;
    bool early = true;                      // the attention's window from the heads' all-gather on
    bool quit = false;                       // the collectives' windows end when the collective has arrived
  };
  void set_windows(const Windows& w);
  // Set the speed levers (Tune bits; each set's captured graphs are kept). Test programs only.
  void set_tune(uint32_t bits);
  // Replay steps as CUDA graphs or run them eager (Options::graphs; the same bits).
  void set_graphs(bool on);

  struct Impl;

 private:
  std::unique_ptr<Impl> d_;
};

}  // namespace glm::model
