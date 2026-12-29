// Prefill (docs/upstream/engine.md, "Prefill"): a prompt's positions in chunks of up to Options::prefill_rows rows, through
// the same layers as the decode step with the kernels' prefill paths: the FP8 projections as attn's tensor-core
// gemm() over the whole chunk (kTunePfGemm, on by default: each output equals the 16-row GEMV's bit for bit, attn's
// test P; off: the 16-row GEMV launches), the BF16 router as attn's gemm_bf16() (kTunePfRouter; the BF16 GEMV's
// bits), the head (only for kFlagLogits) as 16-row GEMVs, attn_prep, index_select (its prefill path: staged queries,
// the merged score-and-select launches) and sparse_attn over the whole chunk, the routed and shared experts' GEMMs
// (moe_prefill). A sublayer ends in a reduce-scatter by rows of the f32 partials
// (the all-reduce's sums, in rank order), the residual add and RMSNorm on this rank's quarter of the rows (attn's
// rmsnorm: the fused all-reduce's bits), and an all-gather of the quarter's residual and normed rows. So every
// value the decode step computes row by row is computed here with the same bits, except the routed experts'
// (prefill sums their K in another order, docs/upstream/experts.md § 6). The MTP layer's cache is filled for the chunk's rows
// (eh_proj, its input norm, its x-projection and attn_prep: no attention, no MoE). With kTunePfOverlap (default) the
// layers run on two pieces of the chunk's rows, a piece's collectives on a second stream while the other piece
// computes (prefill_chunk below); the same bits.
#include <algorithm>
#include <array>
#include <cstdio>
#include <functional>
#include <vector>

#include "comm/collectives.h"
#include "model/impl.h"

namespace glm::model {

using namespace detail;
using ::glm::GemvOut;
using ::glm::GemvSeg;

struct Model::Impl::Pre {
  int cap = 0;  // rows a chunk (a multiple of 16)
  int32_t *tok = nullptr, *pos = nullptr, *slot = nullptr, *mpos = nullptr, *mslot = nullptr;
  int32_t *c3 = nullptr, *rr = nullptr;  // images: the rows' (t, h, w), and 0, 1, 2 ...
  uint32_t* rx = nullptr;                // their RoPE rows, the row before the chunk first
  uint16_t *emb, *eb, *h, *xn, *xg, *qr, *q, *iq, *u, *o, *hm;
  uint16_t* wscratch = nullptr;  // the NVFP4 projections dequantised for the GEMM (kGemmScratchElems bf16, 75.5 MB)
  float *iw, *part, *yr, *ys, *qa, *qb, *gl, *rw;
  int* ridx;
  // the split attention, kSub rows at a time: all ranks' queries, the partials out and in; the indexer's candidates
  uint16_t *ent, *ikey, *aq, *aqr, *av, *av2;
  float *po, *pml, *aml, *aml2;
  int *cand, *cand_all;
  uint32_t *cand_key, *cand_key_all;
  // the keys each row reads on this rank [M][kShardMaxKeys]; lkeys: with cycle 1's window, a table a loop group
  uint32_t *keys, *lkeys;
  int *nk, *lnk;
  uint16_t* ci;  // the loop cycle's input
  // the gathered cache of the pass at work, every position in order (rep), and cycle 1's own from its window on (repw)
  uint8_t *rep, *repw;
  float* beta;
  float* scores = nullptr;
  uint32_t* work = nullptr;
  int idx_rows = 0;
  void* ws = nullptr;
  // kTunePfOverlap: the collectives' stream (the highest priority, so that a collective's waiting blocks get the next
  // free SMs) and a ring of events for the dependencies between it and st
  cudaStream_t cs = nullptr;
  static constexpr int kEv = 1024;
  cudaEvent_t ev[kEv] = {};
  unsigned evi = 0;
};
// its buffers live as long as the process (one model a process)
void Model::Impl::PreFree::operator()(Pre* p) const { delete p; }

namespace {
constexpr int kEmbSub = 1024;  // rows of an embedding all-gather
constexpr int kMaxPieces = 8;
constexpr int kSub = 512;  // rows of an attention sub-chunk (a row's queries and partials: 64 KB each)
}

void Model::Impl::prefill_alloc() {
  if (pre) return;
  using namespace ::glm;
  pre.reset(new Pre());
  Pre& p = *pre;
  const size_t M = p.cap = opt.prefill_rows;
  p.tok = dalloc<int32_t>(M), p.pos = dalloc<int32_t>(M), p.slot = dalloc<int32_t>(M);
  p.c3 = dalloc<int32_t>((M + 1) * 3), p.rx = dalloc<uint32_t>((M + 1) * 32), p.rr = dalloc<int32_t>(M + 1);
  {
    std::vector<int32_t> v(M + 1);
    for (size_t i = 0; i <= M; ++i) v[i] = (int32_t)i;
    CUDA_CHECK(cudaMemcpy(p.rr, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
  }
  p.mpos = dalloc<int32_t>(M), p.mslot = dalloc<int32_t>(M);
  p.emb = dalloc<uint16_t>(M * kDim);
  p.eb = dalloc<uint16_t>((size_t)kEmbSub * kRanks * kDim);
  p.h = dalloc<uint16_t>(M * kDim), p.xn = dalloc<uint16_t>(M * kDim);
  p.xg = dalloc<uint16_t>(M * kRanks * kXRows);
  p.iw = dalloc<float>(M * kIdxHeads);
  p.qr = dalloc<uint16_t>(M * kQLora);
  p.q = dalloc<uint16_t>(M * kOProjK);
  p.iq = dalloc<uint16_t>(M * kIdxHeads * kIdxDim);
  p.u = dalloc<uint16_t>(M * kHeads * kKvLora);     // the MTP fill's normed input too
  p.o = dalloc<uint16_t>(M * kOProjK);
  p.hm = dalloc<uint16_t>(M * kDenseInterRank);  // the shared expert's h too (512 a row)
  p.wscratch = dalloc<uint16_t>(kGemmScratchElems);
  p.part = dalloc<float>(M * kDim);  // the MTP fill's [M][12288] bf16 input too
  p.yr = dalloc<float>(M * kDim), p.ys = dalloc<float>(M * kDim);
  p.qa = dalloc<float>(M / kRanks * kDim), p.qb = dalloc<float>(M / kRanks * kDim);
  p.gl = dalloc<float>(M * gx::kE);
  p.rw = dalloc<float>(M * gx::kTopK);
  p.ridx = dalloc<int>(M * gx::kTopK);
  const size_t S = std::min<size_t>(M, kSub), A = kHeadsAllRanks, K = kShardMaxKeys;
  p.ent = dalloc<uint16_t>(M * kLat), p.ikey = dalloc<uint16_t>(M * kIdxDim);
  p.aq = dalloc<uint16_t>(S * A * kKvLora), p.aqr = dalloc<uint16_t>(S * A * kRope);
  p.av = dalloc<uint16_t>(S * A * kKvLora), p.av2 = dalloc<uint16_t>(S * A * kKvLora);
  p.po = dalloc<float>(S * A * kKvLora), p.pml = dalloc<float>(S * A * 2);
  p.aml = dalloc<float>(S * A * 2), p.aml2 = dalloc<float>(S * A * 2);
  p.cand = dalloc<int>(S * kTopK), p.cand_all = dalloc<int>(S * kRanks * kTopK);
  p.cand_key = dalloc<uint32_t>(S * kTopK), p.cand_key_all = dalloc<uint32_t>(S * kRanks * kTopK);
  p.keys = dalloc<uint32_t>(M * K), p.nk = dalloc<int>(M);
  p.lkeys = dalloc<uint32_t>(kLoopGroups * M * K), p.lnk = dalloc<int>(kLoopGroups * M);
  p.rep = dalloc<uint8_t>((size_t)opt.max_ctx * kEntryNvfp4), p.repw = dalloc<uint8_t>((M + 2 * kWindow) * kEntryNvfp4);
  p.ci = dalloc<uint16_t>(M * kDim), p.beta = dalloc<float>(M);
  p.idx_rows = (int)std::clamp<size_t>(opt.index_scratch / (idx_ld * 4), 16, S);
  p.scores = dalloc<float>((size_t)p.idx_rows * idx_ld);
  p.work = dalloc<uint32_t>(index_scratch_words(p.idx_rows));
  p.ws = dalloc<uint8_t>(gx::prefill_ws_bytes((int)M));
  int lo = 0, hi = 0;
  CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
  CUDA_CHECK(cudaStreamCreateWithPriority(&p.cs, cudaStreamNonBlocking, hi));
  for (auto& e : p.ev) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
}

namespace {
// y rows [0, M) of one projection, 16 rows a launch (the GEMVs serve 1-16 rows)
template <class F>
void rows16(int M, F f) {
  for (int r0 = 0; r0 < M; r0 += kMaxRows) f(r0, std::min(kMaxRows, M - r0));
}
}  // namespace

// impl.h
void detail::pf_proj(bool use_gemm, const uint16_t* x, int ldx, int M, int K, const GemvSeg* segs, int nseg, GemvOut out,
             int splitk, cudaStream_t st, bool pdl, uint16_t* scratch, size_t scratch_elems) {
  for (int i = 0; i < nseg; ++i)  // every segment carries its format
    if (segs[i].fmt != ::glm::WFmt::kBF16 && segs[i].fmt != ::glm::WFmt::kBF16T && segs[i].fmt != ::glm::WFmt::kNVFP4)
      die("pf_proj: segment %d of format %d (BF16, kBF16T or NVFP4 only)", i, (int)segs[i].fmt);
  if (use_gemm && M > kMaxRows) {  // NVFP4 segments through the scratch (attn's gemm() refuses them without one)
    ::glm::gemm(x, ldx, M, K, segs, nseg, out, splitk, st, pdl, scratch, scratch_elems);
    return;
  }
  const size_t es = out == GemvOut::kF32 ? 4 : 2;
  for (int r0 = 0; r0 < M; r0 += kMaxRows) {
    GemvSeg s[::glm::kMaxSegs];
    for (int i = 0; i < nseg; ++i) s[i] = segs[i], s[i].y = static_cast<char*>(segs[i].y) + (size_t)r0 * segs[i].ldy * es;
    ::glm::gemv(x + (size_t)r0 * ldx, ldx, std::min(kMaxRows, M - r0), K, s, nseg, out, splitk, st, pdl);
  }
}

// A sublayer's end over rows [r0, r0 + m) of a chunk (r0 a multiple of 4, mp = m rounded up to 4): the partials a
// (and b) reduce-scattered by rows, the residual add and the next norm on this rank's quarter of the piece's rows,
// the quarter's h and xn rows all-gathered. A row's sums are the four ranks' partials added in rank order wherever
// the piece boundaries fall, and the add and the norm go row by row: any split of the chunk gives the same bits.
// sum2 (the MoE layer with one rounding): a + b in f32 is this rank's one contribution (the send copy adds them), so
// one reduce-scatter; else b is a second partial reduced on its own, y = bf16(bf16(sum a) + bf16(sum b)).
static void sublayer_end(const comm::DevChannel& ch, int rank, Model::Impl::Pre& p, int r0, int m, const float* a,
                         const float* b, const uint16_t* norm, cudaStream_t st, int blocks, bool sum2 = false,
                         bool round2 = false) {
  const int mp = (m + kRanks - 1) / kRanks * kRanks, rq = mp / kRanks;
  float* qa = p.qa + (size_t)(r0 / kRanks) * kDim;
  float* qb = p.qb + (size_t)(r0 / kRanks) * kDim;
  if (b && sum2) {
    comm::reduce_scatter_rows_f32_sum2(ch, a + (size_t)r0 * kDim, b + (size_t)r0 * kDim, kDim, qa, kDim, rq, kDim, st,
                                       blocks);
    b = nullptr;
  } else {
    comm::reduce_scatter_rows_f32(ch, a + (size_t)r0 * kDim, kDim, qa, kDim, rq, kDim, st, blocks);
    if (b) comm::reduce_scatter_rows_f32(ch, b + (size_t)r0 * kDim, kDim, qb, kDim, rq, kDim, st, blocks);
  }
  uint16_t* hq = p.h + ((size_t)r0 + (size_t)rank * rq) * kDim;
  ops::add_rows(hq, qa, b ? qb : nullptr, (size_t)rq * kDim, hq, st, round2);  // h = bf16(res + sum) (round2: + bf16(sum))
  const comm::AgSeg s{hq, p.h + (size_t)r0 * kDim, (size_t)rq * kEmbRow};
  comm::allgather_multi(ch, &s, 1, st, blocks);
  ::glm::rmsnorm(p.h + (size_t)r0 * kDim, kDim, norm, ::glm::kNormEps, kDim, p.xn + (size_t)r0 * kDim, kDim, mp, st);
}

namespace {
struct Piece {
  int r0, m;
};
}  // namespace

// The layers of a chunk run piece by piece with kTunePfOverlap (docs/upstream/engine.md, "Prefill overlap"): each sublayer
// computes the pieces' rows in order on st while the sublayer ends of the pieces before run on p.cs, so the ring's
// time hides behind the compute. A row's arithmetic is the whole chunk's: the projections, the router, the indexer,
// the attention and the experts compute a row alike whatever rows share the launch (attn's test P, experts.h's
// moe_prefill), a piece's attention reads the cache entries its own and the earlier pieces' attn_prep wrote, and
// sublayer_end's bits do not depend on the split. One ring channel: every collective goes to p.cs, in the same order
// on every rank. A piece's x-projection and indexer-query all-gathers are short and the compute waits for them, so a
// sublayer end (long) goes to p.cs only after the next piece's short ones ("deferred"); its wait for the compute it
// reduces is an event on p.cs. Off (one piece, cs = st): the unpipelined chunk's launches in their order.
void Model::Impl::prefill_chunk(int sl, int a, int M, const int32_t* tokens, bool last, uint32_t flags, Sink* sink, const ImageRows& im) {
  using namespace ::glm;
  Pre& p = *pre;
  std::vector<int32_t> ids(tokens, tokens + M);
  for (int32_t& t : ids)
    if (t >= kImageId) t = -1;  // embed_local: nobody's; embed_pick: rank 0's block
  CUDA_CHECK(cudaMemcpyAsync(p.tok, ids.data(), (size_t)M * 4, cudaMemcpyHostToDevice, st));
  // the rows' RoPE: the table's rows `pos`, or with images a small table of the chunk's own, row 1 + r for row r and row 0 for
  // the row before the chunk (mtp_fill's pending row)
  const uint32_t* rope = this->rope;
  const int32_t* rr = nullptr;
  std::array<int32_t, 3>& pc = pend_c[sl];
  if (im.c3) {
    std::vector<int32_t> c((size_t)(M + 1) * 3);
    if (pend_pos[sl] == a - 1) std::copy(pc.begin(), pc.end(), c.begin());
    std::copy(im.c3, im.c3 + (size_t)M * 3, c.begin() + 3);
    for (const int32_t v : c)
      if (v < 0 || v >= rope_positions) die("model: prefill at %d: a RoPE position of %d", a, v);
    CUDA_CHECK(cudaMemcpyAsync(p.c3, c.data(), c.size() * 4, cudaMemcpyHostToDevice, st));
    ops::rope_mix(this->rope, p.c3, M + 1, p.rx, st);
    rope = p.rx, rr = p.rr + 1;
  }
  const uint16_t* irows = im.rows;
  ops::iota(p.pos, p.slot, a, sl, M, st);
  // the embedding (vocabulary-split: each rank its own rows, all-gathered by sub-chunks), kept for the MTP fill
  for (int s0 = 0; s0 < M; s0 += kEmbSub) {
    const int n = std::min(kEmbSub, M - s0);
    ops::embed_local(embed, p.tok + s0, n, rank, p.eb, st, false);
    const size_t rb = kEmbRow, ld = rb * kRanks;
    for (int r = s0; r < s0 + n;) {  // rank 0's image rows into its block
      int e = r;
      while (e < s0 + n && ids[e] < 0) ++e;
      if (e == r) {
        ++r;
        continue;
      }
      if (rank == 0) {
        if (!irows) die("model: prefill at %d: image rows without their contents", a + r);
        CUDA_CHECK(cudaMemcpy2DAsync(p.eb + (size_t)(r - s0) * kRanks * kDim, ld, irows, rb, rb, e - r, cudaMemcpyHostToDevice, st));
        irows += (size_t)(e - r) * kDim;
      }
      r = e;
    }
    const comm::glm::RowSeg g{p.eb + (size_t)rank * kDim, ld, p.eb, ld, rb};
    comm::glm::allgather_rows(ch, &g, 1, n, st);
    ops::embed_pick(p.eb, p.tok + s0, p.pos + s0, false, n, p.emb + (size_t)s0 * kDim, st, false);
  }
  CUDA_CHECK(cudaMemcpyAsync(p.h, p.emb, (size_t)M * kEmbRow, cudaMemcpyDeviceToDevice, st));
  rmsnorm(p.h, kDim, lw[0].attn_norm, kNormEps, kDim, p.xn, kDim, M, st);

  // the pieces: a multiple of 64 rows each (the last the rest), at least Options::prefill_min_piece
  std::vector<Piece> pcs;
  const int minp = std::max(64, opt.prefill_min_piece);
  if (tune(kTunePfOverlap) && !prof && M >= 2 * minp) {
    const int n = std::clamp(opt.prefill_pieces, 1, kMaxPieces);
    const int rows = (std::max(minp, (M + n - 1) / n) + 63) / 64 * 64;
    for (int r0 = 0; r0 < M; r0 += rows) pcs.push_back({r0, std::min(rows, M - r0)});
  } else {
    pcs.push_back({0, M});
  }
  const int P = (int)pcs.size();
  const bool ov = P > 1;
  const cudaStream_t cs = ov ? p.cs : st;
  const int cb = ov ? std::clamp(opt.prefill_comm_blocks, 1, 16) : 16;
  const bool c8 = !tune(kTuneMoeBf16Combine);  // the MoE layers' yr + ys in one reduce-scatter (one rounding of the sum)
  const bool r2 = tune(kTuneResRound2);        // the residual adds' old double rounding (output-changing)
  auto rec = [&](cudaStream_t s) {  // a fresh event recorded on s (a ring of them, each waited on long before reuse)
    const cudaEvent_t e = p.ev[p.evi++ % Pre::kEv];
    CUDA_CHECK(cudaEventRecord(e, s));
    return e;
  };
  auto after = [](cudaStream_t s, cudaEvent_t e) {
    if (e) CUDA_CHECK(cudaStreamWaitEvent(s, e, 0));
  };
  std::vector<cudaEvent_t> done(P, nullptr);    // piece j's last sublayer end on cs (null: nothing to wait for)
  std::vector<std::function<void()>> deferred;  // sublayer ends to queue after the next piece's short collectives
  auto flush = [&] {
    for (auto& f : deferred) f();
    deferred.clear();
  };
  // piece j's sublayer end, to run on cs after the compute queued on st so far
  auto end_of = [&](int j, const float* x, const float* y, const uint16_t* norm) -> std::function<void()> {
    const cudaEvent_t e = ov ? rec(st) : nullptr;
    return [=, this, &p, &done, &pcs, &rec, &after] {
      after(cs, e);
      sublayer_end(ch, rank, p, pcs[j].r0, pcs[j].m, x, y, norm, cs, cb, c8, r2);
      done[j] = ov ? rec(cs) : nullptr;
    };
  };
  // a short collective on cs, the compute waiting for it
  auto short_coll = [&](const std::function<void(cudaStream_t)>& f) {
    if (ov) after(cs, rec(st));
    f(cs);
    if (ov) after(st, rec(cs));
  };

  // How a pass's attention reaches the keys the other ranks hold. Large chunks: gather the pass's whole cache for the time
  // it runs (264 bytes received a position) and compute this rank's heads here. Small chunks far into a context: as the
  // decode step, all heads over the own quarter (100 KB received a row, whatever the context).
  const bool rep = (size_t)(a + M) * 264 < (size_t)M * 100000;
  const size_t eb = kEntryNvfp4;
  // positions [e0, e1) (multiples of 4 cover them) of pass i's cache of this slot into dst (dst: position 0's place)
  auto gather_cache = [&](int i, int e0, int e1, uint8_t* dst, cudaStream_t s) {
    const ShardCache c = shard_of(i);
    e0 = e0 / 4, e1 = (e1 + 3) / 4;
    const comm::glm::RowSeg g{c.kv + ((size_t)sl * c.slot_stride + e0) * eb, eb, dst + (size_t)e0 * 4 * eb, 4 * eb, eb};
    comm::glm::allgather_rows(ch, &g, 1, e1 - e0, s, 16);
  };
  const int w0 = std::max(0, a - kWindow) / 4 * 4;  // repw's first position
  uint8_t* repw = p.repw - (size_t)w0 * eb;
  const bool G = tune(kTunePfGemm);
  // a projection over a piece's rows: one GEMM (NVFP4 through p.wscratch, the stream's order keeping its uses apart)
  auto PJ = [&](const uint16_t* x, int ldx, int m, int K, const GemvSeg* s, int n, GemvOut o, int sk) {
    pf_proj(G, x, ldx, m, K, s, n, o, sk, st, false, p.wscratch, kGemmScratchElems);
  };
  for (int i = 0; i < kPasses; ++i) {
    const int l = pass_of(i).layer, cyc = pass_of(i).cycle;
    const detail::LayerW& w = lw[l];
    const bool full = full_indexer(l) && cyc != 1;
    const int xr = full ? kXRows : kXRowsShared;
    const uint16_t* next_norm = i + 1 < kPasses ? lw[pass_of(i + 1).layer].attn_norm : norm_w;
    const size_t grp = cyc >= 0 ? (size_t)(l - kPrelude) / 4 * p.cap : 0;
    for (int j = 0; j < P; ++j) {  // attention
      const int r0 = pcs[j].r0, m = pcs[j].m;
      after(st, done[j]);  // the piece's rows out of the pass before
      if (loop_edge(i)) {
        const int c = (i - kPrelude) / kLoop;
        ops::loop_edge(p.h + (size_t)r0 * kDim, p.ci + (size_t)r0 * kDim, p.beta + r0, c > 0, c < kCycles ? gate_w[c] : nullptr,
                       c < kCycles ? gate_b[c] : nullptr, m, st, false);
        if (c > 0) rmsnorm(p.h + (size_t)r0 * kDim, kDim, w.attn_norm, kNormEps, kDim, p.xn + (size_t)r0 * kDim, kDim, m, st);
      }
      uint16_t* xg = p.xg + (size_t)r0 * kRanks * xr;
      float* iw = p.iw + (size_t)r0 * kIdxHeads;
      uint16_t* iq = p.iq + (size_t)r0 * kIdxHeads * kIdxDim;
      {
        GemvSeg s[3];
        const int ns = std::min(w.xsegs(xg + (size_t)rank * xr, kRanks * xr, s), full ? 3 : 2);
        PJ(p.xn + (size_t)r0 * kDim, kDim, m, kDim, s, ns, GemvOut::kBF16, 4);
      }
      if (full) index_weights(p.xn + (size_t)r0 * kDim, m, w.wproj, kIdxHeadsRank, iw + kIdxHeadsRank * rank, kIdxHeads, st);
      mark(kKXproj, l);
      short_coll([&](cudaStream_t s) { comm::glm::allgather_xproj(ch, xg, iw, m, full, s); });
      mark(kKAgX, l);
      PrepArgs pa;
      pa.xg = xg, pa.xrows = xr, pa.pos = p.pos + r0, pa.rope = rope, pa.rr = rr ? rr + r0 : nullptr, pa.q_norm = w.q_norm, pa.kv_norm = w.kv_norm;
      pa.by_row = true, pa.kv.kv = p.ent;
      if (full) pa.k_norm_w = w.k_norm_w, pa.k_norm_b = w.k_norm_b, pa.ik.k = reinterpret_cast<uint8_t*>(p.ikey);
      pa.qr = p.qr + (size_t)r0 * kQLora;
      attn_prep(pa, m, st);
      shard_write(p.ent, p.pos + r0, p.slot + r0, m, rank, true, shard_of(i), st);
      if (full) shard_write_key(p.ikey, p.pos + r0, p.slot + r0, m, rank, ik_of(l), st);
      mark(kKPrep, l);
      {
        const GemvSeg s[2] = {w.q_b.seg(p.q + (size_t)r0 * kOProjK, kOProjK),
                              w.iq_b.seg(iq + (size_t)rank * kIdxHeadsRank * kIdxDim, kIdxHeads * kIdxDim)};
        PJ(p.qr + (size_t)r0 * kQLora, kQLora, m, kQLora, s, full ? 2 : 1, GemvOut::kBF16, 1);
      }
      mark(kKQb, l);
      if (full) short_coll([&](cudaStream_t s) { comm::glm::allgather_idxq(ch, iq, m, s); });
      mark(kKAgQ, l);
      const size_t K = kShardMaxKeys;
      if (full) {
        // each rank's best 2,048 of the keys it holds, exchanged; then the keys of the exact top-2048 held here. Rows at
        // positions below 2048 read everything before them: no candidates
        const int dense = std::clamp(kTopK - a, r0, r0 + m);
        for (int s0 = r0; s0 < r0 + m;) {
          const int n = s0 < dense ? dense - s0 : std::min(p.idx_rows, r0 + m - s0);
          if (s0 >= dense) {
            index_select(IdxQuery{p.iq + (size_t)s0 * kIdxHeads * kIdxDim, p.iw + (size_t)s0 * kIdxHeads}, p.pos + s0,
                         p.slot + s0, n, rope, ik_of(l), 0, index_owner(rank), IdxScratch{p.scores, idx_ld, p.work}, p.cand,
                         p.cand_key, st, false, rr ? rr + s0 : nullptr);
            mark(kKIndex, l);
            short_coll([&](cudaStream_t s) { comm::glm::allgather_cand(ch, p.cand, p.cand_key, p.cand_all, p.cand_key_all, n, s); });
          }
          const int who = rep ? -1 : rank;  // the gathered cache: every key; else the ones held here
          index_merge_own(p.cand_all, p.cand_key_all, p.pos + s0, n, who, false, p.keys + s0 * K, p.nk + s0, st);
          if (cyc == 0)
            index_merge_own(p.cand_all, p.cand_key_all, p.pos + s0, n, who, true, p.lkeys + (grp + s0) * K, p.lnk + grp + s0, st);
          mark(kKCand, l);
          s0 += n;
        }
      }
      uint16_t* u = p.u + (size_t)r0 * kHeads * kKvLora;
      const uint32_t* kk = cyc == 1 ? p.lkeys + grp * K : p.keys;
      const int* nn = cyc == 1 ? p.lnk + grp : p.nk;
      if (rep) {  // the first piece brings everything before it, a later one only its own positions; cycle 1 two caches
        const int e0 = j ? a + r0 : 0, e1 = a + r0 + m;
        short_coll([&](cudaStream_t s) {
          gather_cache(cyc == 1 ? i - kLoop : i, e0, e1, p.rep, s);
          if (cyc == 1) gather_cache(i, j ? e0 : w0, e1, repw, s);
        });
        mark(kKAgHeads, l);
      }
      // the piece before's sublayer end (the layer before's last piece's), behind all of this piece's short collectives
      // (the candidates' and the cache's too: on the one stream they would wait for it, and the compute for them)
      flush();
      for (int s0 = r0; s0 < r0 + m; s0 += kSub) {
        const int n = std::min(kSub, r0 + m - s0);
        const uint16_t* q = p.q + (size_t)s0 * kOProjK;
        if (rep) {
          GemvSeg s = w.w_uk.seg(p.aq, kHeads * kKvLora);
          s.group_rows = kKvLora, s.x_group = kQkDim;
          PJ(q, kOProjK, n, kNope, &s, 1, GemvOut::kBF16, 1);
          ops::take_qrope(q, p.aqr, -1, n, st, false);
          mark(kKUk, l);
          shard_attn(p.aq, p.aqr, p.pos + s0, nullptr, rope, true, ShardCache{p.rep, 0, 0}, ShardCache{repw, 0, 0}, kk + s0 * K,
                     nn + s0, n, ShardScratch{p.po, p.pml, 1, true}, p.u + (size_t)s0 * kHeads * kKvLora, p.aml, st, false, rr ? rr + s0 : nullptr);
          mark(kKAttn, l);
          continue;
        }
        {
          GemvSeg s = w.w_uk.seg(p.aq + (size_t)rank * kHeads * kKvLora, kHeadsAllRanks * kKvLora);
          s.group_rows = kKvLora, s.x_group = kQkDim;
          PJ(q, kOProjK, n, kNope, &s, 1, GemvOut::kBF16, 1);
          ops::take_qrope(q, p.aqr, rank, n, st, false);
        }
        mark(kKUk, l);
        short_coll([&](cudaStream_t s) {
          const size_t lb = (size_t)kHeads * kKvLora * 2, rb = (size_t)kHeads * kRope * 2;
          const comm::glm::RowSeg g[2] = {{p.aq + (size_t)rank * kHeads * kKvLora, lb * kRanks, p.aq, lb * kRanks, lb},
                                          {p.aqr + (size_t)rank * kHeads * kRope, rb * kRanks, p.aqr, rb * kRanks, rb}};
          comm::glm::allgather_rows(ch, g, 2, n, s);
        });
        mark(kKAgHeads, l);
        shard_attn(p.aq, p.aqr, p.pos + s0, p.slot + s0, rope, true, shard_of(cyc == 1 ? i - kLoop : i),
                   cyc == 1 ? shard_of(i) : ShardCache{}, kk + s0 * K, nn + s0, n, ShardScratch{p.po, p.pml, 1, false}, p.av, p.aml, st,
                   false, rr ? rr + s0 : nullptr);
        mark(kKAttn, l);
        short_coll([&](cudaStream_t s) {
          const size_t vb = (size_t)kHeads * kKvLora * 2, mb = (size_t)kHeads * 8;
          const comm::A2aSeg g[2] = {{p.av, vb, p.av2, vb, vb}, {p.aml, mb, p.aml2, mb, mb}};
          comm::alltoall_rows(ch, g, 2, n, s, 16);
        });
        shard_merge(p.av2, p.aml2, n, p.u + (size_t)s0 * kHeads * kKvLora, st);
        mark(kKA2a, l);
      }
      {
        GemvSeg s = w.w_uv.seg(p.o + (size_t)r0 * kOProjK, kOProjK);
        s.group_rows = kVDim, s.x_group = kKvLora;
        PJ(u, kHeads * kKvLora, m, kKvLora, &s, 1, GemvOut::kBF16, 1);
        mark(kKUv, l);
        const GemvSeg d = w.o_proj.seg(p.part + (size_t)r0 * kDim, kDim);
        PJ(p.o + (size_t)r0 * kOProjK, kOProjK, m, kOProjK, &d, 1, GemvOut::kF32, 1);
      }
      mark(kKOproj, l);
      deferred.push_back(end_of(j, p.part, nullptr, w.ffn_norm));
    }
    flush();
    mark(kKAr1, l);
    for (int j = 0; j < P; ++j) {  // the MLP or the MoE
      const int r0 = pcs[j].r0, m = pcs[j].m;
      const uint16_t* x = p.xn + (size_t)r0 * kDim;
      after(st, done[j]);  // the piece's normed rows
      std::function<void()> e;
      if (dense_layer(l)) {
        const GemvSeg s = w.gate_up.seg(p.hm + (size_t)r0 * kDenseInterRank, kDenseInterRank);
        PJ(x, kDim, m, kDim, &s, 1, GemvOut::kSwiGLU, 1);
        const GemvSeg d = w.down.seg(p.part + (size_t)r0 * kDim, kDim);
        PJ(p.hm + (size_t)r0 * kDenseInterRank, kDenseInterRank, m, kDenseInterRank, &d, 1, GemvOut::kF32, 1);
        e = end_of(j, p.part, nullptr, next_norm);
      } else {
        float* gl = p.gl + (size_t)r0 * gx::kE;
        if (m > kMaxRows && tune(kTunePfRouter)) {
          GemvSeg s;
          s.fmt = WFmt::kBF16, s.w = w.router, s.n = gx::kE, s.y = gl, s.ldy = gx::kE;
          gemm_bf16(x, kDim, m, kDim, &s, 1, GemvOut::kF32, 4, st);
        } else {
          rows16(m, [&](int q0, int n) {
            GemvSeg s;
            s.fmt = WFmt::kBF16, s.w = w.router, s.n = gx::kE, s.y = gl + (size_t)q0 * gx::kE, s.ldy = gx::kE;
            gemv(x + (size_t)q0 * kDim, kDim, n, kDim, &s, 1, GemvOut::kF32, 4, st);
          });
        }
        {  // the BF16 shared expert (decode's GEMVs' bits, split-K 4 / 1): h into p.hm, its f32 partials into p.ys
          uint16_t* hs = p.hm + (size_t)r0 * kSharedInterRank;
          const GemvSeg g = w.sh_gate_up.seg(hs, kSharedInterRank);
          PJ(x, kDim, m, kDim, &g, 1, GemvOut::kSwiGLU, 4);
          const GemvSeg d = w.sh_down.seg(p.ys + (size_t)r0 * kDim, kDim);
          PJ(hs, kSharedInterRank, m, kSharedInterRank, &d, 1, GemvOut::kF32, 1);
        }
        mark(kKShared, l);
        int* ridx = p.ridx + (size_t)r0 * gx::kTopK;
        float* rw = p.rw + (size_t)r0 * gx::kTopK;
        gx::route(gl, w.router_bias, m, ridx, rw, st, false);
        gx::moe_prefill(w.moe, reinterpret_cast<const __nv_bfloat16*>(x), ridx, rw, m, p.ws, p.yr + (size_t)r0 * kDim,
                        p.ys + (size_t)r0 * kDim, st);
        e = end_of(j, p.yr, p.ys, next_norm);
      }
      mark(kKMlp, l);
      if (ov && j + 1 == P) deferred.push_back(e);  // behind the next layer's first short collectives
      else e();
    }
    mark(kKAr2, l);
    if (flags & kFlagDump) {
      flush();
      if (ov) after(st, rec(cs));
      dump_rows(sink, i, "hidden", p.pos, M, p.h, kEmbRow);
    }
  }
  flush();
  if (ov) after(st, rec(cs));  // the chunk's collectives done before anything else uses the ring
  // p.xn: the final normed rows
  if (flags & kFlagDump) dump_rows(sink, -1, "final", p.pos, M, p.xn, kEmbRow);
  if (flags & kFlagLogits)
    rows16(M, [&](int r0, int n) {
      GemvSeg s;
      s = head.seg(logits, kVocabRank);
      gemv(p.xn + (size_t)r0 * kDim, kDim, n, kDim, &s, 1, GemvOut::kF32, 1, st);
      gather_logits(sink, logits, p.pos + r0, n, false);
    });
  if (opt.drafts) mtp_fill(sl, a, M, rr != nullptr);
  if (im.c3) std::copy(im.c3 + (size_t)(M - 1) * 3, im.c3 + (size_t)M * 3, pc.begin());
  else pc.fill(a + M - 1);
  mark(kKMtp, kMtpLayer);
  (void)last;
}

// The MTP cache entries of the chunk's rows whose next token is known: t in [a - 1 (a pending row), a + M - 1).
// Row t: e = the embedding of token t + 1 (the chunk's row t + 1 - a), hid = the final hidden of row t (the pending
// row's, saved by the chunk before, or this chunk's row t - a). The last row waits for the token after it.
void Model::Impl::mtp_fill(int sl, int a, int M, bool images) {
  using namespace ::glm;
  Pre& p = *pre;
  const bool pend = pend_pos[sl] == a - 1 && a > 0;
  const int t0 = pend ? a - 1 : a, n = a + M - 1 - t0;
  if (n > 0) {
    const uint16_t* e = p.emb + (size_t)(t0 + 1 - a) * kDim;
    const uint16_t* hid = p.xn;
    if (pend) {  // the pending row then rows 0 .. M - 2, in p.h (free after the layers)
      CUDA_CHECK(cudaMemcpyAsync(p.h, m_pend + (size_t)sl * kDim, kEmbRow, cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(p.h + kDim, p.xn, (size_t)(M - 1) * kEmbRow, cudaMemcpyDeviceToDevice, st));
      hid = p.h;
    }
    uint16_t* x12 = reinterpret_cast<uint16_t*>(p.part);  // [n][12288] bf16 = [n][6144] f32's bytes
    uint16_t* mx = reinterpret_cast<uint16_t*>(p.yr);
    uint16_t* mxn = p.u;
    // position 0's embedding is zeroed (vLLM's rule; the decode pass's embed_pick does the same)
    if (t0 == 0) CUDA_CHECK(cudaMemsetAsync(p.emb + (size_t)(1 - a) * kDim, 0, kEmbRow, st));
    mtp_project(n, e, hid, x12, mx);
    ops::iota(p.mpos, p.mslot, t0, sl, n, st);
    const detail::LayerW& w = lw[kMtpLayer];
    rmsnorm(mx, kDim, w.attn_norm, kNormEps, kDim, mxn, kDim, n, st);
    {
      GemvSeg s[3];
      const int ns = w.xsegs(p.xg + (size_t)rank * kXRows, kRanks * kXRows, s);
      pf_proj(tune(kTunePfGemm), mxn, kDim, n, kDim, s, ns, GemvOut::kBF16, 4, st, false, p.wscratch, kGemmScratchElems);
    }
    index_weights(mxn, n, w.wproj, kIdxHeadsRank, p.iw + kIdxHeadsRank * rank, kIdxHeads, st);
    comm::glm::allgather_xproj(ch, p.xg, p.iw, n, true, st);
    PrepArgs pa;
    pa.xg = p.xg, pa.xrows = kXRows, pa.pos = p.mpos, pa.rope = images ? p.rx : rope, pa.q_norm = w.q_norm, pa.by_row = true;
    pa.kv_norm = w.kv_norm, pa.k_norm_w = w.k_norm_w, pa.k_norm_b = w.k_norm_b, pa.ik.k = reinterpret_cast<uint8_t*>(p.ikey);
    pa.qr = p.qr, pa.kv.kv = p.ent;
    if (images) pa.rr = p.rr + (pend ? 0 : 1);
    attn_prep(pa, n, st);
    shard_write(p.ent, p.mpos, p.mslot, n, rank, true, shard_of(kMtpPass), st);
    shard_write_key(p.ikey, p.mpos, p.mslot, n, rank, ik_of(kMtpLayer), st);
  }
  CUDA_CHECK(cudaMemcpyAsync(m_pend + (size_t)sl * kDim, p.xn + (size_t)(M - 1) * kDim, kEmbRow, cudaMemcpyDeviceToDevice, st));
  pend_pos[sl] = a + M - 1;
}

uint64_t Model::Impl::prefill(int sl, int a, int M, const int32_t* tokens, const Sampling* sp, uint32_t flags, Sink* sink,
                               const ImageRows* imp) {
  if (!bound) die("model: prefill before bind");
  if (sl < 0 || sl >= opt.slots || a < 0 || M < 1 || a + M > opt.max_ctx - kMaxDrafts ||
      (size_t)sl * stride + a + M + opt.drafts > pool_positions())
    die("model: prefill of positions [%d, %d) in slot %d (max_ctx %d)", a, a + M, sl, opt.max_ctx);
  prefill_alloc();
  if (n_steps) wait(n_steps - 1);  // the steps queued before have finished with the shared buffers
  CUDA_CHECK(cudaEventRecord(ev_pf[0], st));
  ImageRows im = imp ? *imp : ImageRows{};
  const int rlast = im.c3 ? im.c3[(size_t)(M - 1) * 3] : a + M - 1;
  for (int c0 = 0; c0 < M; c0 += pre->cap) {
    const int m = std::min(pre->cap, M - c0);
    prefill_chunk(sl, a + c0, m, tokens + c0, c0 + m == M, flags, sink, im);
    if (im.c3) im.c3 += (size_t)m * 3;
    if (im.rows) im.rows += (size_t)std::count_if(tokens + c0, tokens + c0 + m, [](int32_t t) { return t >= kImageId; }) * kDim;
  }
  uint64_t ret = ~0ull;
  if (sp) {  // the last row's sample, as a step of one row: the head, the sampler, the draft passes
    const uint64_t n = n_steps;
    if (n >= (uint64_t)ops::kInSlots) wait(n - ops::kInSlots);
    ops::StepIn& in = in_h[n % ops::kInSlots];
    for (int r = 0; r < kMaxRows; ++r) in.tokens[r] = tokens[M - 1], in.pos[r] = a + M - 1, in.slot[r] = sl, in.sess[r] = 0, in.rr[r] = rlast;
    for (auto& s : in.samp) s = ops::StepSamp{sp->seed, sp->temperature, sp->top_p, sp->top_k, sp->n_top};
    in.rows = 1, in.nsess = 1, in.step = (uint32_t)n;
    const int se = (int)(n % ops::kOutSlots);
    CUDA_CHECK(cudaEventRecord(ev_beg[se], st));
    ops::step_in(in_h, in_ctr, fb, in_d, st, false);
    CUDA_CHECK(cudaMemcpyAsync(xn, pre->xn + (size_t)((M - 1) % pre->cap) * kDim, kEmbRow, cudaMemcpyDeviceToDevice, st));
    ::glm::GemvSeg s;
    s = head.seg(logits, kVocabRank);
    ::glm::gemv(xn, kDim, 1, kDim, &s, 1, GemvOut::kF32, 1, st);
    ops::sample(ch, logits, rank * kVocabRank, in_d, out_h, fb, samp_ctr, st, opt.drafts == 0, 1, ctl_h);
    if (opt.drafts) {
      drafts(1, 0, nullptr);
      pend_pos[sl] = -1;
    }
    CUDA_CHECK(cudaEventRecord(ev_end[se], st));
    n_steps = n + 1;
    ret = n;
  }
  CUDA_CHECK(cudaEventRecord(ev_pf[1], st));
  return ret;
}

}  // namespace glm::model
