// The TP=4 decode step (model.h; docs/upstream/engine.md "The decode step"): the layer runner over attn/, experts/ and comm/,
// one CUDA graph per row count, PDL between kernels, the paced L2 prefetch on a side stream.
#include "model/model.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>

#include "comm/collectives.h"
#include "model/impl.h"

namespace glm::model {

using namespace detail;
using ::glm::GemvOut;
using ::glm::GemvSeg;

namespace {
constexpr int kMaxSplits = 32;
constexpr size_t kChannelCap = 4u << 20;  // the step's largest post: 16 rows of two f32 partials (786 KB)
// the decode indexer's score scratch: kMaxRows rows of the whole context
size_t align_up(size_t x, size_t a) { return (x + a - 1) / a * a; }
}  // namespace

const char* kclass_name(int c) {
  static const char* n[kKClasses] = {"embed",   "x-projection", "xproj all-gather", "attn_prep", "q_b + wq_b",
                                     "idxq all-gather", "index_select", "W_UK", "sparse_attn", "W_UV",
                                     "o_proj", "all-reduce 1 (+norm)", "MLP / MoE", "all-reduce 2 (+norm)", "head",
                                     "sample", "MTP draft passes", "shared expert", "candidates all-gather + merge",
                                     "heads all-gather", "attention all-to-all + merge", "loop gates"};
  return c >= 0 && c < kKClasses ? n[c] : "?";
}

// ---- construction ---------------------------------------------------------------------------------------------

Model::Impl::Impl(int r, const Options& opts) : rank(r), opt(opts) {
  if (opt.max_ctx < 1 || opt.max_ctx > (1 << 20)) die("model: max_ctx %d (1 .. 1,048,576)", opt.max_ctx);
  if (opt.page < 0 || opt.page > opt.max_ctx) die("model: pages of %d positions (0 .. max_ctx %d)", opt.page, opt.max_ctx);
  if (opt.slots < 1 || opt.slots > (opt.page ? kMaxPages : kMaxSess))
    die("model: %d slots (1 .. %d)", opt.slots, opt.page ? kMaxPages : kMaxSess);
  if (opt.drafts < 0 || opt.drafts > kMaxDrafts) die("model: %d draft passes (0 .. %d)", opt.drafts, kMaxDrafts);
  if (opt.prefill_rows < 16 || opt.prefill_rows > kMaxChunk || opt.prefill_rows % 16)
    die("model: prefill chunks of %d rows (16 .. %d, a multiple of 16)", opt.prefill_rows, kMaxChunk);
  if (opt.page % 4) die("model: pages of %d positions (a multiple of 4: the cache is split by position %% 4)", opt.page);
  if (opt.fp8_index_keys) die("model: the split indexer keeps BF16 keys");
  if (!opt.attn_splits) opt.attn_splits = 12;  // the split attention's measured best; fixed, as verify steps need
  if (opt.attn_splits > kMaxSplits) die("model: attention splits %d (1 .. %d)", opt.attn_splits, kMaxSplits);
  opt.max_ctx = (int)align_up(opt.max_ctx, 256);
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  int lo = 0, hi = 0;
  CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
  if (opt.l2pf) {
    CUDA_CHECK(cudaStreamCreateWithPriority(&sc, cudaStreamNonBlocking, hi));
    pfs = dalloc<PfState>(1);
  }
  CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));
  for (auto& e : ev_beg) CUDA_CHECK(cudaEventCreate(&e));
  for (auto& e : ev_end) CUDA_CHECK(cudaEventCreate(&e));
  for (auto& e : ev_pf) CUDA_CHECK(cudaEventCreate(&e));

  stride = opt.page ? (size_t)opt.page : (size_t)opt.max_ctx;
  alloc_caches();
  ctl_h = halloc<uint32_t>(1);

  const int R = kMaxRows;
  h = dalloc<uint16_t>((size_t)R * kDim);
  xn = dalloc<uint16_t>((size_t)R * kDim);
  hfin = dalloc<uint16_t>((size_t)R * kDim);
  xg = dalloc<uint16_t>((size_t)R * kRanks * ::glm::kXRows);
  iw = dalloc<float>((size_t)R * ::glm::kIdxHeads);
  qr = dalloc<uint16_t>((size_t)R * ::glm::kQLora);
  q = dalloc<uint16_t>((size_t)R * ::glm::kOProjK);
  iq = dalloc<uint16_t>((size_t)R * ::glm::kIdxHeads * ::glm::kIdxDim);
  qlat = dalloc<uint16_t>((size_t)R * ::glm::kHeadsAllRanks * ::glm::kKvLora);
  u = dalloc<uint16_t>((size_t)R * ::glm::kHeads * ::glm::kKvLora);
  o = dalloc<uint16_t>((size_t)R * ::glm::kOProjK);
  hm = dalloc<uint16_t>((size_t)R * ::glm::kDenseInterRank);
  ebuf = dalloc<uint16_t>((size_t)R * kRanks * kDim);
  part = dalloc<float>((size_t)R * kDim);
  yr = dalloc<float>((size_t)2 * R * kDim);
  gl = dalloc<float>((size_t)R * gx::kE);
  rw = dalloc<float>((size_t)R * gx::kTopK);
  ridx = dalloc<int>((size_t)R * gx::kTopK);
  logits = dalloc<float>((size_t)R * kVocabRank);
  topk = dalloc<int>((size_t)R * ::glm::kTopK);
  idx_ld = align_up(opt.max_ctx / 4 + 1, 1024);  // a rank scores the keys it holds
  idx_scores = dalloc<float>((size_t)R * idx_ld);
  idx_work = dalloc<uint32_t>(::glm::index_scratch_words(R));
  att_o = dalloc<float>((size_t)R * kRanks * opt.attn_splits * ::glm::kHeads * ::glm::kKvLora);
  att_ml = dalloc<float>((size_t)R * kRanks * opt.attn_splits * ::glm::kHeads * 2);
  ent = dalloc<uint16_t>((size_t)R * ::glm::kLat), ikey = dalloc<uint16_t>((size_t)R * ::glm::kIdxDim);
  aqr = dalloc<uint16_t>((size_t)R * ::glm::kHeadsAllRanks * ::glm::kRope);
  for (uint16_t** p : {&av, &av2}) *p = dalloc<uint16_t>((size_t)kRanks * R * ::glm::kHeads * ::glm::kKvLora);
  for (float** p : {&aml, &aml2}) *p = dalloc<float>((size_t)kRanks * R * ::glm::kHeads * 2);
  const size_t K = ::glm::kShardMaxKeys;
  keys = dalloc<uint32_t>(R * K), m_keys = dalloc<uint32_t>(R * K), c_keys = dalloc<uint32_t>(R * K);
  nk = dalloc<int>(R), m_nk = dalloc<int>(R), c_nk = dalloc<int>(R);
  lkeys = dalloc<uint32_t>(kLoopGroups * R * K), lnk = dalloc<int>(kLoopGroups * R);
  cand = dalloc<int>((size_t)R * ::glm::kTopK), cand_all = dalloc<int>((size_t)R * kRanks * ::glm::kTopK);
  cand_key = dalloc<uint32_t>((size_t)R * ::glm::kTopK), cand_key_all = dalloc<uint32_t>((size_t)R * kRanks * ::glm::kTopK);
  ci = dalloc<uint16_t>((size_t)R * kDim), beta = dalloc<float>(R);
  moe_ws = dalloc<uint8_t>(gx::decode_ws_bytes());
  m_x12 = dalloc<uint16_t>((size_t)R * kEhK);
  m_xg = dalloc<uint16_t>((size_t)R * kDim);
  m_h = dalloc<uint16_t>((size_t)R * kDim);
  m_xn = dalloc<uint16_t>((size_t)R * kDim);
  m_tok = dalloc<int32_t>(R);
  m_pos = dalloc<int32_t>(R);
  m_topk = dalloc<int>((size_t)R * ::glm::kTopK);
  m_cand = dalloc<comm::glm::Cand>(2 * R);
  m_best = dalloc<comm::glm::Cand>(2 * R);
  m_draft = dalloc<int32_t>((size_t)kMaxDrafts * kMaxSess);
  m_lead = dalloc<float>((size_t)kMaxDrafts * kMaxSess);
  m_all = dalloc<comm::glm::Cand>(2 * R);
  m_sel = dalloc<int32_t>(kMaxSess);
  m_acc = dalloc<int32_t>(kMaxSess);
  c_h = dalloc<uint16_t>((size_t)kMaxSess * kDim);
  c_xn = dalloc<uint16_t>((size_t)kMaxSess * kDim);
  c_topk = dalloc<int>((size_t)kMaxSess * ::glm::kTopK);
  c_tok = dalloc<int32_t>(kMaxSess);
  c_pos = dalloc<int32_t>(kMaxSess), c_rr = dalloc<int32_t>(kMaxSess);
  c_slot = dalloc<int32_t>(kMaxSess);

  in_h = halloc<ops::StepIn>(ops::kInSlots);
  in_d = dalloc<ops::StepIn>(1);
  in_ctr = dalloc<uint32_t>(1);
  fb = dalloc<int32_t>(kMaxRows);
  out_h = halloc<SampleOut>(ops::kOutSlots);
  samp_ctr = dalloc<uint32_t>(1);
}

// caches: every slot holds `stride` positions of every layer (and the MTP layer); a paged session runs on across
// the slots after its own
void Model::Impl::alloc_caches() {
  if (st) CUDA_CHECK(cudaStreamSynchronize(st));
  for (auto& p : kv) {
    if (p) CUDA_CHECK(cudaFree(p));
    p = nullptr;
  }
  for (IdxCache& c : ik) {
    if (c.k) CUDA_CHECK(cudaFree(c.k));
    if (c.ks) CUDA_CHECK(cudaFree(c.ks));
    c = IdxCache{};
  }
  if (m_pend) CUDA_CHECK(cudaFree(m_pend));
  const size_t P = pool_positions();
  for (auto& p : kv) p = dalloc<uint8_t>(P / 4 * ::glm::kEntryNvfp4);
  for (int i = 0; i < kIdxCaches; ++i) {
    IdxCache& c = ik[i];
    c.fp8 = opt.fp8_index_keys;
    c.slot_stride = stride / 4;
    c.k = dalloc<uint8_t>(P / 4 * ::glm::kIdxEntryBf16);
  }
  m_pend = dalloc<uint16_t>((size_t)opt.slots * kDim);
  pend_pos.assign(opt.slots, -1), pend_c.assign(opt.slots, {});
}

Model::Impl::~Impl() {
  if (st) cudaStreamSynchronize(st);
  for (auto& g : graphs) cudaGraphExecDestroy(g.second);
}

void Model::Impl::bind_common(comm::Ring& ring) {
  ch = ring.dev();
  if (ch.cap < kChannelCap) die("model: the ring's channel holds %u B a rank (at least %zu)", ch.cap, kChannelCap);
  auto ok = [](const Proj& p, bool q4) {
    return p.w && (q4 ? p.fmt == ::glm::WFmt::kNVFP4 : p.fmt == ::glm::WFmt::kBF16 || p.fmt == ::glm::WFmt::kBF16T);
  };
  for (int l = 0; l < kCacheLayers; ++l) {
    const LayerW& w = lw[l];
    if (!w.attn_norm || !ok(w.q_a, true) || !ok(w.kv_a, true) || !ok(w.q_b, true) || !ok(w.w_uk, false) || !ok(w.w_uv, true) ||
        !ok(w.o_proj, true) || !w.ffn_norm)
      die("model: layer %d's attention weights are missing or in the wrong format", l);
    if (full_layer(l) && (!ok(w.wk, false) || !ok(w.iq_b, false) || !w.wproj || !w.k_norm_w)) die("model: layer %d's indexer weights are missing", l);
    if (dense_layer(l) ? !ok(w.gate_up, true) || !ok(w.down, true)
                       : !w.router || !w.moe.pool || !w.moe.desc || !ok(w.sh_gate_up, true) || !ok(w.sh_down, true) ||
                             w.moe.sh.fused() || !gx::fmt_known(w.moe.fmt) || w.exp_bytes <= 0)
      die("model: layer %d's MLP weights are missing", l);
  }
  if (!embed || !ok(head, false) || !norm_w || !rope) die("model: the global weights are missing");
  if (opt.drafts && (!ok(mtp.eh, false) || !mtp.enorm || !mtp.hnorm || !mtp.head_norm)) die("model: the MTP weights are missing");
  ring.barrier();
  make_draft_head();
  bound = true;
}

// ---- profiling marks ------------------------------------------------------------------------------------------

void Model::Impl::mark(int cls, int layer) {
  if (!prof) return;
  if (in_mtp) cls = kKMtp, layer = kMtpLayer;
  cudaEvent_t e;
  CUDA_CHECK(cudaEventCreate(&e));
  CUDA_CHECK(cudaEventRecord(e, st));
  pev.push_back(e);
  pmarks.emplace_back(cls, layer);
}

// ---- the paced L2 prefetch ------------------------------------------------------------------------------------

// Window w of layer l (detail::l2pf_window); the budgets: the collectives' measured times (engine/comm/ring.h) at R rows,
// the attention's lower bound (docs/upstream/attention.md).
void Model::Impl::l2pf(int w, int i_pass, int R) {
  if (!sc || !l2pf_on || prof || i_pass >= kPasses) return;
  const int l = pass_of(i_pass).layer;
  const LayerW& L = lw[l];
  const bool full = full_layer(l) && pass_of(i_pass).cycle != 1;
  // each projection one range of its format's bytes (an INT4 tile carries its scales and zero points; no scale tables)
  PfTarget t[kPfTargets] = {};
  auto set = [&](int i, int j, const void* p, size_t n) { t[i].p[j] = p, t[i].n[j] = n; };
  auto proj = [&](int i, int j, const Proj& w) { set(i, j, w.w, w.bytes()); };
  proj(kPfXproj, 0, L.q_a), proj(kPfXproj, 1, L.kv_a);
  if (full) proj(kPfXproj, 2, L.wk);
  proj(kPfQb, 0, L.q_b);
  if (full) proj(kPfQb, 1, L.iq_b);
  proj(kPfUk, 0, L.w_uk);
  proj(kPfUv, 0, L.w_uv);
  proj(kPfOproj, 0, L.o_proj);
  if (dense_layer(l)) {
    proj(kPfFfn0, 0, L.gate_up);
  } else {  // the step's order: router, the shared expert's gate/up and down, then the routed experts
    set(kPfFfn0, 0, L.router, (size_t)gx::kE * kDim * 2);
    proj(kPfFfn1, 0, L.sh_gate_up), proj(kPfFfn1, 1, L.sh_down);
  }
  const int r = std::min(R, 8);
  float us = win.us[w - 1];
  if (us <= 0) return;
  us += w == 1   ? win.row * (r - 1)                             // the FFN all-reduce before layer l
        : w == 2 ? 0.f                                           // the x-projection all-gather
        : w == 3 ? (full ? win.full : 0.f) + win.row3 * (r - 1)  // the attention
                 : win.row * (r - 1);                            // the o_proj all-reduce
  fork(sc);
  const bool coll = w != 3 && win.quit;
  l2pf_window(t, i_pass, w, us, win.gbps, coll ? ch.ready : nullptr, coll ? ch.seq : nullptr, pfs, sc);
}

// ---- one layer ------------------------------------------------------------------------------------------------

void Model::Impl::embed_rows(const int32_t* tok, const int32_t* pos, int R, bool zero_pos0, uint16_t* out) {
  const bool P = pdl();
  ops::embed_local(embed, tok, R, rank, ebuf, st, P);
  const size_t rb = (size_t)kEmbRow, ld = rb * kRanks;
  const comm::glm::RowSeg s{ebuf + (size_t)rank * kDim, ld, ebuf, ld, rb};
  comm::glm::allgather_rows(ch, &s, 1, R, st, 0, 0, P);
  ops::embed_pick(ebuf, tok, pos, zero_pos0, R, out, st, P);
}

void Model::Impl::layer(int i, int R, const int32_t* pos, const int32_t* rr, const int32_t* slot, uint16_t* h_, uint16_t* xn_, uint32_t* kk,
                        int* nn, uint32_t* wk, int* wn, const uint16_t* next_norm, bool index_on, Sink* sink,
                        uint32_t flags) {
  using namespace ::glm;
  const int l = pass_at(i).layer;
  const bool again = pass_at(i).cycle == 1;  // the loop's second cycle: the first one's keys and cache, and its own window
  const detail::LayerW& w = lw[l];
  const bool full = full_layer(l) && !again, P = pdl();
  const int xr = full ? kXRows : kXRowsShared;
  // the x-projection: this rank's rows into its block of xg [R][4][xr]; the indexer's head weights beside it
  {
    GemvSeg s[3];
    const int ns = std::min(w.xsegs(xg + (size_t)rank * xr, kRanks * xr, s), full ? 3 : 2);
    if (full && tune(kTuneIw)) {
      GemvIw g;
      g.wproj = w.wproj, g.nh = kIdxHeadsRank, g.w = iw + kIdxHeadsRank * rank, g.ldw = kIdxHeads;
      gemv(xn_, kDim, R, kDim, s, ns, GemvOut::kBF16, 4, st, P, &g);
    } else {
      gemv(xn_, kDim, R, kDim, s, ns, GemvOut::kBF16, 4, st, P);
      if (full) index_weights(xn_, R, w.wproj, kIdxHeadsRank, iw + kIdxHeadsRank * rank, kIdxHeads, st, P);
    }
  }
  mark(kKXproj, l);
  l2pf(2, i, R);
  comm::glm::allgather_xproj(ch, xg, iw, R, full, st, P);
  mark(kKAgX, l);
  {  // the rows' entries, then this rank's own into its caches
    PrepArgs a;
    a.xg = xg, a.xrows = xr, a.pos = pos, a.rope = rope, a.rr = rr, a.q_norm = w.q_norm, a.kv_norm = w.kv_norm, a.by_row = true;
    if (full) a.k_norm_w = w.k_norm_w, a.k_norm_b = w.k_norm_b, a.ik.k = reinterpret_cast<uint8_t*>(ikey);
    a.qr = qr, a.kv.kv = ent;
    attn_prep(a, R, st, P);
    shard_write(ent, pos, slot, R, rank, true, shard_of(i), st, P);
    if (full) shard_write_key(ikey, pos, slot, R, rank, ik_of(l), st, P);
  }
  mark(kKPrep, l);
  const bool idx = full && index_on;
  {  // q_b and wq_b in one call, a launch a format family
    const GemvSeg s[2] = {w.q_b.seg(q, kOProjK),
                          w.iq_b.seg(iq + (size_t)rank * kIdxHeadsRank * kIdxDim, kIdxHeads * kIdxDim)};
    gemv(qr, kQLora, R, kQLora, s, idx ? 2 : 1, GemvOut::kBF16, 1, st, P);
  }
  mark(kKQb, l);
  if (idx) {  // each rank's best 2,048 of the keys it holds, exchanged; then the keys of the exact top-2048 held here
    comm::glm::allgather_idxq(ch, iq, R, st, P);
    mark(kKAgQ, l);
    index_select(IdxQuery{iq, iw}, pos, slot, R, rope, ik_of(l), 0, index_owner(rank), IdxScratch{idx_scores, idx_ld, idx_work},
                 cand, cand_key, st, P, rr);
    mark(kKIndex, l);
    comm::glm::allgather_cand(ch, cand, cand_key, cand_all, cand_key_all, R, st, P);
    index_merge_own(cand_all, cand_key_all, pos, R, rank, false, kk, nn, st, P);
    if (wk) index_merge_own(cand_all, cand_key_all, pos, R, rank, true, wk, wn, st, P);
    mark(kKCand, l);
  }
  {  // absorbed W_UK: head h's q_nope (192) -> q_lat (512), into this rank's heads of qlat [R][64][512]
    GemvSeg s = w.w_uk.seg(qlat + (size_t)rank * kHeads * kKvLora, kHeadsAllRanks * kKvLora);
    s.group_rows = kKvLora, s.x_group = kQkDim;
    gemv(q, kOProjK, R, kNope, &s, 1, GemvOut::kBF16, 1, st, P);
    ops::take_qrope(q, aqr, rank, R, st, P);
  }
  mark(kKUk, l);
  if (win.early) l2pf(3, i, R);
  {  // all heads' queries on every rank
    const size_t lb = (size_t)kHeads * kKvLora * 2, rb = (size_t)kHeads * kRope * 2;
    const comm::glm::RowSeg g[2] = {{qlat + (size_t)rank * kHeads * kKvLora, lb * kRanks, qlat, lb * kRanks, lb},
                                    {aqr + (size_t)rank * kHeads * kRope, rb * kRanks, aqr, rb * kRanks, rb}};
    comm::glm::allgather_rows(ch, g, 2, R, st, 0, 0, P);
  }
  mark(kKAgHeads, l);
  if (!win.early) l2pf(3, i, R);
  shard_attn(qlat, aqr, pos, slot, rope, true, shard_of(again ? i - kLoop : i), again ? shard_of(i) : ShardCache{}, kk, nn, R,
             ShardScratch{att_o, att_ml, opt.attn_splits}, av, aml, st, P, rr);
  mark(kKAttn, l);
  {  // the partial means and weights to the heads' ranks, merged there
    const size_t vb = (size_t)kHeads * kKvLora * 2, mb = (size_t)kHeads * 8;
    const comm::A2aSeg a[2] = {{av, vb, av2, vb, vb}, {aml, mb, aml2, mb, mb}};
    comm::alltoall_rows(ch, a, 2, R, st, 8);
    shard_merge(av2, aml2, R, u, st, P);
  }
  mark(kKA2a, l);
  {  // absorbed W_UV: head h's latent (512) -> v (256)
    GemvSeg s = w.w_uv.seg(o, kOProjK);  // INT4 on 4-76, else BF16
    s.group_rows = kVDim, s.x_group = kKvLora;
    gemv(u, kHeads * kKvLora, R, kKvLora, &s, 1, GemvOut::kBF16, 1, st, P);
  }
  mark(kKUv, l);
  {  // o_proj's f32 partials (INT4 on 4-76, else BF16); the FP8 base engine's posting variant (oproj.cu, FP8-only) is gone
    const GemvSeg s = w.o_proj.seg(part, kDim);
    gemv(o, kOProjK, R, kOProjK, &s, 1, GemvOut::kF32, 1, st, P);
  }
  mark(kKOproj, l);
  l2pf(4, i, R);
  const int ars = tune(kTuneArRow) ? 1 : 0;  // the fused all-reduces' blocks: one a row, or the default slices
  const bool r2 = tune(kTuneResRound2);       // the residual adds' old double rounding (output-changing)
  comm::glm::allreduce_add_norm(ch, part, R, h_, h_, w.ffn_norm, kNormEps, xn_, st, P, ars, r2);
  mark(kKAr1, l);
  if ((flags & kFlagDump) && l == kMtpLayer) dump_rows(sink, l, "attn", pos, R, h_, kEmbRow);  // mtpgold's diagnostics
  if (dense_layer(l)) {
    const GemvSeg s = w.gate_up.seg(hm, kDenseInterRank);
    gemv(xn_, kDim, R, kDim, &s, 1, GemvOut::kSwiGLU, 1, st, P);
    const GemvSeg d = w.down.seg(part, kDim);
    gemv(hm, kDenseInterRank, R, kDenseInterRank, &d, 1, GemvOut::kF32, 1, st, P);
    mark(kKMlp, l);
    l2pf(1, i + 1, R);
    comm::glm::allreduce_add_norm(ch, part, R, h_, h_, next_norm, kNormEps, xn_, st, P, ars, r2);
  } else {
    GemvSeg s;  // the router's logits: fp32 products of bf16 values, f32 sums
    s.fmt = WFmt::kBF16, s.w = w.router, s.n = gx::kE, s.y = gl, s.ldy = gx::kE;
    gemv(xn_, kDim, R, kDim, &s, 1, GemvOut::kF32, 4, st, P);
    if ((flags & kFlagDump) && l == kMtpLayer) dump_rows(sink, l, "router", pos, R, gl, (size_t)gx::kE * 4);
    // the BF16 shared expert through the GEMV (docs/upstream/experts.md § 8.3): gate/up interleaved with the SwiGLU epilogue
    // (h = bf16(bf16(silu(g)) * u)) at split-K 4, then down to f32 partials in ys. The one-rounding rule (the default): k_down
    // adds ys into yr's f32 sum after the routed experts and one all-reduce takes yr (posted or not), rounded once.
    // kTuneMoeBf16Combine (the old order, output-changing): ys the all-reduce's second partial (forwarded when
    // posted), y = bf16(bf16(sum routed) + bf16(sum shared))
    float* ys = yr + (size_t)R * kDim;
    const bool c8 = !tune(kTuneMoeBf16Combine);
    // kTuneShFused: the same two GEMVs' work inside the routed kernels (gx::SharedW::bgu, bd: their K split, MMA
    // order and epilogues, so the same h and ys bits), its gate/up tasks ahead of the routed ones in k_up and its down
    // in k_down, which computes ys (into yr's sum, or as the second partial)
    gx::LayerW moe = w.moe;
    if (tune(kTuneShFused) && w.sh_gate_up.fmt == WFmt::kBF16T && w.sh_down.fmt == WFmt::kBF16T) {
      moe.sh.bgu = static_cast<const uint8_t*>(w.sh_gate_up.w);
      moe.sh.bd = static_cast<const uint8_t*>(w.sh_down.w);
    } else {
      const GemvSeg g = w.sh_gate_up.seg(hm, kSharedInterRank);
      gemv(xn_, kDim, R, kDim, &g, 1, GemvOut::kSwiGLU, gx::kShParts, st, P);
      const GemvSeg d = w.sh_down.seg(ys, kDim);
      gemv(hm, kSharedInterRank, R, kSharedInterRank, &d, 1, GemvOut::kF32, 1, st, P);
      mark(kKShared, l);
    }
    gx::DecodeCfg dc;
    dc.pdl = P;
    dc.up = opt.moe_up;
    dc.xpf = tune(kTuneUpXpf);
    dc.ysum = c8;
    if (tune(kTuneRoute)) dc.logits = gl, dc.bias = w.router_bias;
    else gx::route(gl, w.router_bias, R, ridx, rw, st, P);
    const bool post = tune(kTunePost);
    if (post) dc.post = &ch;
    gx::moe_decode(moe, reinterpret_cast<const __nv_bfloat16*>(xn_), ridx, rw, R, moe_ws, yr, ys, st, dc);
    mark(kKMlp, l);
    l2pf(1, i + 1, R);
    if (c8) {
      if (post) comm::glm::allreduce_add_norm_posted(ch, R, h_, h_, next_norm, kNormEps, xn_, st, P, ars, r2);
      else comm::glm::allreduce_add_norm(ch, yr, R, h_, h_, next_norm, kNormEps, xn_, st, P, ars, r2);
    } else {
      if (post) comm::glm::allreduce2_add_norm_posted(ch, R, h_, h_, next_norm, kNormEps, xn_, st, P, ars, r2);
      else comm::glm::allreduce2_add_norm(ch, yr, ys, R, h_, h_, next_norm, kNormEps, xn_, st, P, ars, r2);
    }
  }
  mark(kKAr2, l);
  if (flags & kFlagDump) dump_rows(sink, i, "hidden", pos, R, h_, kEmbRow);
}

void Model::Impl::dump_rows(Sink* sink, int L, const char* name, const int32_t* pos_dev, int R, const void* dev,
                            size_t row_bytes) {
  if (rank != 0 || !sink) return;
  CUDA_CHECK(cudaStreamSynchronize(st));
  std::vector<uint8_t> hb((size_t)R * row_bytes);
  std::vector<int32_t> hp(R);
  CUDA_CHECK(cudaMemcpy(hb.data(), dev, hb.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hp.data(), pos_dev, (size_t)R * 4, cudaMemcpyDeviceToHost));
  sink->tensor(L, name, hp.data(), R, hb.data(), row_bytes);
}

void Model::Impl::gather_logits(Sink* sink, const float* lg, const int32_t* pos_dev, int R, bool is_mtp) {
  static float* all = nullptr;
  if (!all) all = dalloc<float>((size_t)kMaxRows * kVocab);
  comm::glm::allgather_logits_f32(ch, lg, kVocabRank, all, R, st, false);
  CUDA_CHECK(cudaStreamSynchronize(st));
  if (rank != 0 || !sink) return;
  std::vector<float> hb((size_t)R * kVocab);
  std::vector<int32_t> hp(R);
  CUDA_CHECK(cudaMemcpy(hb.data(), all, hb.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hp.data(), pos_dev, (size_t)R * 4, cudaMemcpyDeviceToHost));
  sink->logits(hp.data(), R, hb.data(), is_mtp);
}

// ---- the step -------------------------------------------------------------------------------------------------

void Model::Impl::forward(int R, uint32_t flags, Sink* sink, bool chained) {
  const bool P = pdl();
  const int32_t* tok = in_d->tokens;
  const int32_t* pos = in_d->pos;
  const int32_t* slot = in_d->slot;
  ops::step_in(in_h, in_ctr, fb, in_d, st, P);
  embed_rows(tok, pos, R, false, h);
  ::glm::rmsnorm(h, kDim, lw[0].attn_norm, ::glm::kNormEps, kDim, xn, kDim, R, st, P);
  mark(kKEmbed, -1);
  for (int i = 0; i < kPasses; ++i) {
    const Pass p = pass_of(i);
    if (loop_edge(i)) {
      const int c = (i - kPrelude) / kLoop;
      ops::loop_edge(h, ci, beta, c > 0, c < kCycles ? gate_w[c] : nullptr, c < kCycles ? gate_b[c] : nullptr, R, st, P);
      if (c > 0) ::glm::rmsnorm(h, kDim, lw[p.layer].attn_norm, ::glm::kNormEps, kDim, xn, kDim, R, st, P);
      mark(kKLoop, p.layer);
    }
    // cycle 0 also keeps its keys with cycle 1's window; cycle 1 reads those
    const size_t g = p.cycle >= 0 ? (size_t)(p.layer - kPrelude) / 4 : 0;
    uint32_t* lk = lkeys + g * kMaxRows * ::glm::kShardMaxKeys;
    int* ln = lnk + g * kMaxRows;
    layer(i, R, pos, in_d->rr, slot, h, xn, p.cycle == 1 ? lk : keys, p.cycle == 1 ? ln : nk, p.cycle == 0 ? lk : nullptr,
          p.cycle == 0 ? ln : nullptr, i + 1 < kPasses ? lw[pass_of(i + 1).layer].attn_norm : norm_w, true, sink, flags);
  }
  if (forked) join(sc), forked = false;
  {  // the vocabulary-split head on the final normed rows: f32 logits (the reference's golden form)
    ::glm::GemvSeg s;
    s = head.seg(logits, kVocabRank);
    ::glm::gemv(xn, kDim, R, kDim, &s, 1, GemvOut::kF32, 1, st, P);
  }
  mark(kKHead, -1);
  if (flags & kFlagDump) dump_rows(sink, -1, "final", pos, R, xn, kEmbRow);
  if (flags & kFlagLogits) gather_logits(sink, logits, pos, R, false);
  ops::sample(ch, logits, rank * kVocabRank, in_d, out_h, fb, samp_ctr, st, step_passes == 0, R, ctl_h);
  mark(kKSample, -1);
  if (step_passes) drafts(R, step_nsess, chained ? step_passes : 1, flags, sink, chained);
}

template <class F>
void Model::Impl::run(uint64_t key, bool replay, F&& work) {
  if (!replay || !warm[key]) {
    work();
    warm[key] = true;  // the kernels' one-time setup has run outside a capture
    return;
  }
  auto it = graphs.find(key);
  if (it == graphs.end()) {
    cudaGraph_t g;
    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    work();
    CUDA_CHECK(cudaStreamEndCapture(st, &g));
    cudaGraphExec_t e;
    CUDA_CHECK(cudaGraphInstantiate(&e, g, 0));
    CUDA_CHECK(cudaGraphDestroy(g));
    it = graphs.emplace(key, e).first;
  }
  CUDA_CHECK(cudaGraphLaunch(it->second, st));
}

uint64_t Model::Impl::launch(const Batch& b, Sink* sink) {
  if (!bound) die("model: step before bind");
  const int R = b.R;
  const int passes = b.passes < 0 ? opt.drafts : b.passes;
  if (R < 1 || R > kMaxRows || b.nsess < 1 || b.nsess > kMaxSess || passes > opt.drafts || (b.spec && !passes))
    die("model: a step of %d rows, %d sessions, %d draft passes%s (Options::drafts %d)", R, b.nsess, passes,
        b.spec ? ", verifying" : "", opt.drafts);
  // a verify step samples each row as a one-row step would: the split-K may not follow the row count
  if (b.spec && !opt.attn_splits) die("model: a verify step needs a fixed split-K (Options::attn_splits, --splits)");
  for (int r = 0; r < R; ++r) {
    const bool same = r > 0 && b.sess[r] == b.sess[r - 1];
    // the chain of the session's last row writes MTP entries up to passes - 1 positions past it: the last position
    // written is pos + max(passes, 1) - 1 (was "pos + passes <", one short: a verify step whose last row's chain
    // ended on the pool's last position died, docs/upstream/serving.md § 8)
    const int reach = std::max(passes, 1);
    bool ok = b.pos[r] >= 0 && b.pos[r] + reach <= opt.max_ctx && b.slot[r] >= 0 && b.slot[r] < opt.slots &&
              (size_t)b.slot[r] * stride + b.pos[r] + reach <= pool_positions() && b.sess[r] >= 0 &&
              b.sess[r] < b.nsess && (r > 0 || b.sess[r] == 0) && (r + 1 < R || b.sess[r] == b.nsess - 1);
    if (r > 0 && !same) ok &= b.sess[r] == b.sess[r - 1] + 1;
    if (same) ok &= b.slot[r] == b.slot[r - 1] && b.pos[r] == b.pos[r - 1] + 1;
    for (int q = 0; q < r; ++q) ok &= b.sess[q] == b.sess[r] || b.slot[q] != b.slot[r];
    ok &= b.delta[r] <= 0 && b.pos[r] + b.delta[r] >= 0 && (!same || b.delta[r] == b.delta[r - 1]);
    if (!ok) die("model: row %d: position %d, slot %d, session %d", r, b.pos[r], b.slot[r], b.sess[r]);
  }
  step_nsess = b.nsess, step_passes = passes;
  const uint64_t n = n_steps;
  if (n >= (uint64_t)ops::kInSlots) wait(n - ops::kInSlots);  // its StepIn slot has been read
  const auto h0 = std::chrono::steady_clock::now();
  ops::StepIn& in = in_h[n % ops::kInSlots];
  for (int r = 0; r < kMaxRows; ++r) {
    const int q = std::min(r, R - 1);
    in.tokens[r] = r < R ? b.tokens[r] : 0;
    in.pos[r] = b.pos[q], in.slot[r] = b.slot[q], in.sess[r] = b.sess[q], in.rr[r] = b.pos[q] + b.delta[q];
  }
  for (int k = 0; k < kMaxSess; ++k) {
    const Sampling& s = b.sp[std::min(k, b.nsess - 1)];
    in.samp[k] = ops::StepSamp{s.seed, s.temperature, s.top_p, s.top_k, s.n_top};
  }
  in.rows = R, in.nsess = b.nsess, in.step = (uint32_t)n, in.spec = b.spec ? 1 : 0;
  for (int r = 0; r < R; ++r) pend_pos[b.slot[r]] = -1;  // a step's draft pass completes the MTP row before it
  const int slot_ev = (int)(n % ops::kOutSlots);
  CUDA_CHECK(cudaEventRecord(ev_beg[slot_ev], st));
  if (opt.graphs && !b.flags && !prof) {
    // two graphs: the step with its first draft pass, by its rows; and the later passes, the same after every step
    run(gkey(R, std::min(passes, 1)), true, [&] { forward(R, 0, nullptr, false); });
    if (passes) run(gkey(0, passes), true, [&] { chain(step_nsess, 1, step_passes, true); in_mtp = false; });
  } else {
    forward(R, b.flags, sink, true);
  }
  CUDA_CHECK(cudaEventRecord(ev_end[slot_ev], st));
  host_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - h0).count();
  n_steps = n + 1;
  return n;
}

const SampleOut& Model::Impl::wait(uint64_t n) {
  if (n >= n_steps) die("model: wait for step %llu, %llu launched", (unsigned long long)n, (unsigned long long)n_steps);
  const SampleOut& o = out_h[n % ops::kOutSlots];
  const uint32_t want = (uint32_t)n + 1;
  const auto t0 = std::chrono::steady_clock::now();
  for (long spin = 0;; ++spin) {
    const uint32_t s = __atomic_load_n(&o.seq, __ATOMIC_ACQUIRE);
    if (s == want) break;
    if ((int32_t)(s - want) > 0) die("model: the sample of step %llu was overwritten", (unsigned long long)n);
    if ((spin & 0xfffff) == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::seconds(120))
      die("model: step %llu has not finished in 120 s (a rank is gone?)", (unsigned long long)n);
  }
  n_done = std::max(n_done, n + 1);
  return o;
}

// ---- Model ----------------------------------------------------------------------------------------------------

Model::Model(int rank, const Options& opt) : d_(std::make_unique<Impl>(rank, opt)) {}
Model::~Model() = default;
void Model::bind(glw::WeightFile& wf, comm::Ring& ring) {
  d_->bind_file(wf);
  d_->bind_common(ring);
}
void Model::bind_synthetic(const SynthOptions& so, comm::Ring& ring) {
  d_->bind_synth(so);
  d_->bind_common(ring);
}
uint64_t Model::launch(const Batch& b, Sink* sink) { return d_->launch(b, sink); }
uint64_t Model::launch(int R, int pos0, const int32_t* tokens, const Sampling& sp, int slot, uint32_t flags, Sink* sink) {
  Batch b;
  b.R = R, b.nsess = 1, b.flags = flags;
  for (int r = 0; r < R; ++r) b.tokens[r] = tokens[r], b.pos[r] = pos0 + r, b.slot[r] = slot, b.sess[r] = 0;
  b.sp[0] = sp;
  return d_->launch(b, sink);
}
const SampleOut& Model::wait(uint64_t n) { return d_->wait(n); }
uint64_t Model::prefill(int slot, int a, int M, const int32_t* tokens, const Sampling* sp, uint32_t flags, Sink* sink,
                        const ImageRows* im) {
  return d_->prefill(slot, a, M, tokens, sp, flags, sink, im);
}
void Model::reset_slot(int slot) { d_->pend_pos.at(slot) = -1; }
float Model::gpu_ms(uint64_t n) const {
  const int s = (int)(n % ops::kOutSlots);
  CUDA_CHECK(cudaEventSynchronize(d_->ev_end[s]));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, d_->ev_beg[s], d_->ev_end[s]));
  return ms;
}
float Model::prefill_ms() const {
  CUDA_CHECK(cudaEventSynchronize(d_->ev_pf[1]));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, d_->ev_pf[0], d_->ev_pf[1]));
  return ms;
}

static Profile profiled(Model::Impl& I, const std::function<void()>& f) {
  I.prof = true;
  I.pmarks.clear();
  for (cudaEvent_t e : I.pev) cudaEventDestroy(e);
  I.pev.clear();
  I.mark(-1, -1);
  f();
  CUDA_CHECK(cudaStreamSynchronize(I.st));
  I.prof = false;
  Profile p;
  for (size_t i = 1; i < I.pev.size(); ++i) {
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, I.pev[i - 1], I.pev[i]));
    const int c = I.pmarks[i].first, l = I.pmarks[i].second;
    if (c >= 0 && c < kKClasses) p.ms[c] += ms;
    if (l >= 0 && l < kCacheLayers) p.layer_ms[l] += ms;
    p.total_ms += ms;
  }
  return p;
}

Profile Model::profile(const Batch& b) {
  return profiled(*d_, [&] { d_->wait(d_->launch(b, nullptr)); });
}
Profile Model::profile_prefill(int slot, int a, int M, const int32_t* tokens) {
  return profiled(*d_, [&] { d_->prefill(slot, a, M, tokens, nullptr, 0, nullptr); });
}

std::vector<uint64_t> Model::cache_hashes(int slot, int n) const {
  const Impl& I = *d_;
  CUDA_CHECK(cudaStreamSynchronize(I.st));
  std::vector<uint64_t> out;
  auto fnv = [](const uint8_t* p, size_t n_, uint64_t h) {
    for (size_t i = 0; i < n_; ++i) h = (h ^ p[i]) * 0x100000001b3ull;
    return h;
  };
  std::vector<uint8_t> b;
  n = (n - I.rank + 3) / 4;  // this rank's entries of positions [0, n)
  for (int i = 0; i < kKvCaches; ++i) {
    const int l = pass_at(i).layer;
    const size_t bytes = (size_t)n * ::glm::kEntryNvfp4;
    b.resize(bytes);
    CUDA_CHECK(cudaMemcpy(b.data(), I.kv[i] + (size_t)slot * (I.stride / 4) * ::glm::kEntryNvfp4, bytes, cudaMemcpyDeviceToHost));
    uint64_t hsh = fnv(b.data(), bytes, 0xcbf29ce484222325ull);
    if (full_layer(l) && pass_at(i).cycle != 1) {
      const ::glm::IdxCache c = I.ik_of(l);
      const size_t eb = c.fp8 ? ::glm::kIdxDim : ::glm::kIdxEntryBf16;
      b.resize((size_t)n * eb);
      CUDA_CHECK(cudaMemcpy(b.data(), c.k + (size_t)slot * c.slot_stride * eb, b.size(), cudaMemcpyDeviceToHost));
      hsh = fnv(b.data(), b.size(), hsh);
    }
    out.push_back(hsh);
  }
  return out;
}

std::vector<uint16_t> Model::last_hidden(int R) const {
  CUDA_CHECK(cudaStreamSynchronize(d_->st));
  std::vector<uint16_t> v((size_t)R * kDim);
  CUDA_CHECK(cudaMemcpy(v.data(), d_->xn, v.size() * 2, cudaMemcpyDeviceToHost));
  return v;
}
// ---- serving ----------------------------------------------------------------------------------------------------

void Model::set_ctl(uint32_t v) { __atomic_store_n(d_->ctl_h, v, __ATOMIC_RELEASE); }
void Model::prefill_init() { d_->prefill_alloc(); }
void Model::resize_slots(int slots) {
  Impl& I = *d_;
  if (slots < 1 || slots > (I.opt.page ? kMaxPages : kMaxSess)) die("model: resize to %d slots", slots);
  drain();
  for (auto& g : I.graphs) CUDA_CHECK(cudaGraphExecDestroy(g.second));
  I.graphs.clear();
  I.opt.slots = slots;
  I.alloc_caches();
}
size_t Model::cache_pos_bytes() const {
  const Impl& I = *d_;
  (void)I;
  static_assert(::glm::kEntryNvfp4 % 4 == 0);
  return (size_t)kKvCaches * ::glm::kEntryNvfp4 / 4 + (size_t)kIdxCaches * ::glm::kIdxEntryBf16 / 4;
}
namespace {
// n elements of `width` bytes from src to dst positions apart in one array (overlap allowed): pieces no longer than
// the distance, front to back when moving down, back to front when moving up
void move_entries(uint8_t* base, size_t dst, size_t src, size_t n, size_t width, cudaStream_t s) {
  if (dst == src || n == 0) return;
  const size_t d = dst > src ? dst - src : src - dst, piece = std::min(n, d);
  for (size_t k = 0; k < n; k += piece) {
    const size_t m = std::min(piece, n - k), off = dst < src ? k : n - k - m;
    CUDA_CHECK(cudaMemcpyAsync(base + (dst + off) * width, base + (src + off) * width, m * width,
                               cudaMemcpyDeviceToDevice, s));
  }
}
}  // namespace
void Model::cache_copy(int dst, int src, int n) {
  Impl& I = *d_;
  if (dst < 0 || src < 0 || n < 0 || (size_t)std::max(dst, src) * I.stride + n > I.pool_positions()) die("model: cache_copy(%d, %d, %d)", dst, src, n);
  const size_t a = (size_t)dst * (I.stride / 4), b = (size_t)src * (I.stride / 4);
  n = (n + 3) / 4;
  for (uint8_t* p : I.kv) move_entries(p, a, b, n, ::glm::kEntryNvfp4, I.st);
  for (IdxCache& c : I.ik) {
    move_entries(c.k, a, b, n, c.fp8 ? ::glm::kIdxDim : ::glm::kIdxEntryBf16, I.st);
    if (c.fp8) move_entries(reinterpret_cast<uint8_t*>(c.ks), a, b, n, 4, I.st);
  }
  if (dst != src) I.pend_pos.at(dst) = -1;
}
namespace {
template <class F>
void each_cache(const Model::Impl& I, F&& f) {  // f(device base, entry bytes) in cache_get's order
  for (uint8_t* p : I.kv) f(p, (size_t)::glm::kEntryNvfp4);
  for (const IdxCache& c : I.ik) f(c.k, c.fp8 ? (size_t)::glm::kIdxDim : (size_t)::glm::kIdxEntryBf16);
  for (const IdxCache& c : I.ik)
    if (c.fp8) f(reinterpret_cast<uint8_t*>(c.ks), (size_t)4);
}
}  // namespace
void Model::cache_get(int slot, int a, int n, void* host, int block) const {
  const Impl& I = *d_;
  if (slot < 0 || a < 0 || n < 0 || n > block || a % 4 || block % 4 || (size_t)slot * I.stride + a + n > I.pool_positions())
    die("model: cache_get(%d, %d, %d)", slot, a, n);
  const size_t p0 = (size_t)slot * (I.stride / 4) + a / 4;  // whole fours of positions: an entry a rank
  n = (n + 3) / 4, block /= 4;
  CUDA_CHECK(cudaStreamSynchronize(I.st));
  uint8_t* h = static_cast<uint8_t*>(host);
  each_cache(I, [&](uint8_t* base, size_t w) {
    if (n) CUDA_CHECK(cudaMemcpyAsync(h, base + p0 * w, (size_t)n * w, cudaMemcpyDeviceToHost, I.st));
    h += (size_t)block * w;
  });
  CUDA_CHECK(cudaStreamSynchronize(I.st));
}
void Model::cache_put(int slot, int a, int n, const void* host, int block) {
  Impl& I = *d_;
  if (slot < 0 || a < 0 || n < 0 || n > block || a % 4 || block % 4 || (size_t)slot * I.stride + a + n > I.pool_positions())
    die("model: cache_put(%d, %d, %d)", slot, a, n);
  const size_t p0 = (size_t)slot * (I.stride / 4) + a / 4;  // whole fours of positions: an entry a rank
  n = (n + 3) / 4, block /= 4;
  drain();
  const uint8_t* h = static_cast<const uint8_t*>(host);
  each_cache(I, [&](uint8_t* base, size_t w) {
    if (n) CUDA_CHECK(cudaMemcpyAsync(base + p0 * w, h, (size_t)n * w, cudaMemcpyHostToDevice, I.st));
    h += (size_t)block * w;
  });
  CUDA_CHECK(cudaStreamSynchronize(I.st));
  I.pend_pos.at(slot) = -1;
}

void Model::drain() {
  if (d_->n_steps) d_->wait(d_->n_steps - 1);
  CUDA_CHECK(cudaStreamSynchronize(d_->st));
}
int Model::file_expert_layers() const { return d_->real_expert_layers; }
double Model::launch_us() const { return d_->host_us; }
int Model::graph_count() const { return (int)d_->graphs.size(); }
int Model::rank() const { return d_->rank; }
const Options& Model::options() const { return d_->opt; }
size_t Model::weight_bytes() const { return d_->wbytes; }
void Model::set_l2pf(bool on) {
  d_->l2pf_on = on;
  drain();
  for (auto& g : d_->graphs) CUDA_CHECK(cudaGraphExecDestroy(g.second));
  d_->graphs.clear();
}
void Model::set_windows(const Windows& w) {
  d_->win = w;
  set_l2pf(d_->l2pf_on);
}
void Model::set_tune(uint32_t bits) {
  drain();
  d_->opt.tune = bits;
}
void Model::set_prefill(int pieces, int comm_blocks) {
  drain();
  d_->opt.prefill_pieces = pieces, d_->opt.prefill_comm_blocks = comm_blocks;
}
void Model::set_graphs(bool on) {
  drain();
  d_->opt.graphs = on;
}
double Model::step_bytes(double experts, bool with_mtp) const {
  using namespace ::glm;
  // every bound weight in its own format's bytes (Proj::bytes: weight_bytes of BF16 / kBF16T / INT4), the routed
  // experts at the layer's format; per layer as docs/upstream/attention.md § 2 (36.50 / 31.82 MB INT4 full / shared attention,
  // 87.20 / 82.51 MB BF16), the dense MLPs, the shared experts and the head
  const Impl& I = *d_;
  double b = 0;
  for (int i = 0; i < (with_mtp ? kKvCaches : kPasses); ++i) {
    const int l = pass_at(i).layer;
    const LayerW& w = I.lw[l];
    const bool full = full_layer(l) && pass_at(i).cycle != 1;
    b += w.q_a.bytes() + w.kv_a.bytes() + (full ? w.wk.bytes() : 0) + w.q_b.bytes() + w.w_uk.bytes() + w.w_uv.bytes() + w.o_proj.bytes();
    if (full) b += w.iq_b.bytes() + (double)kIdxHeadsRank * kDim * 2;
    if (dense_layer(l)) b += w.gate_up.bytes() + w.down.bytes();
    else b += (double)gx::kE * kDim * 2 + w.sh_gate_up.bytes() + w.sh_down.bytes() + experts * w.exp_bytes;
  }
  b += (double)I.head.bytes() * (with_mtp ? 2 : 1);  // the head (and the draft's)
  if (with_mtp) b += I.mtp.eh.bytes();
  return b;
}

}  // namespace glm::model
