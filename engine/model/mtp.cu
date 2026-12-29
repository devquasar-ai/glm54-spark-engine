// The MTP layer (78) in the decode step: its draft passes (docs/upstream/engine.md, "Drafts"; docs/upstream/model.md § 3).
// Pass 1, every row r of the step (position p, the token t after it, the main model's final hidden h_p after
// model.norm): x = eh_proj([enorm(embed(t)) | hnorm(h_p)]) (the embedding zeroed at position 0), then decoder layer
// 78 (its own cache, its own indexer, its MoE). It writes the MTP cache entry of position p, the one later passes
// attend over. t is the next row's input while the session's rows are given or accepted, else the row's sample
// (ops::mtp_tokens), so the entries of a verify step's accepted rows and of the row after them are exact.
// Each session's chain starts at its chain row c (its last row; a verify step's last accepted row): shared_head.norm
// and the head on row c give draft 1, the token after the bonus (row c's sample). Pass k > 1, a row a session: position
// pos[c] + k - 1, the previous pass's draft and the MTP's own output hidden (before its head norm; the DeepSeek-MTP
// convention, vLLM's), pass 1's top-2048 of row c shared (index_share_for_mtp_iteration). Its cache entry is
// provisional: it lies past the session's history, and the next step's pass 1 writes it again before any row reads it.
#include <cmath>

#include "model/impl.h"

namespace glm::model {

using namespace detail;

void Model::Impl::mtp_project(int n, const uint16_t* e, const uint16_t* hid, uint16_t* x12, uint16_t* out) {
  const bool P = pdl();
  ::glm::rmsnorm(e, kDim, mtp.enorm, ::glm::kNormEps, kDim, x12, kEhK, n, st, P);
  ::glm::rmsnorm(hid, kDim, mtp.hnorm, ::glm::kNormEps, kDim, x12 + kDim, kEhK, n, st, P);
  {  // this rank's 1536 rows of eh_proj into its block of out
    ::glm::GemvSeg s;
    s = mtp.eh.seg(out + (size_t)rank * kEhRows, kDim);  // BF16
    detail::pf_proj(tune(kTunePfGemm), x12, kEhK, n, kEhK, &s, 1, ::glm::GemvOut::kBF16, 1, st, P);
  }
  const size_t ld = (size_t)kDim * 2, rb = (size_t)kEhRows * 2;
  const comm::glm::RowSeg g{out + (size_t)rank * kEhRows, ld, out, ld, rb};
  comm::glm::allgather_rows(ch, &g, 1, n, st, 0, 0, P);
}

namespace {
// The drafts' own copy of the head in NVFP4: a quarter of the bytes a chained pass reads (the step's head stays BF16 and
// checks every draft, so no output depends on this copy). Each 16 weights' scale is the best of the largest value's
// e4m3 code and the seven below it, by squared error.
__device__ constexpr float kQ4[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
__device__ __forceinline__ float e4m3(int c) { return c < 8 ? c * 0x1p-9f : ldexpf(1.f + (c & 7) * .125f, (c >> 3) - 7); }
__device__ __forceinline__ int q4_code(float a) {  // a >= 0, in units of the scale
  return a < .25f ? 0 : a < .75f ? 1 : a < 1.25f ? 2 : a < 1.75f ? 3 : a < 2.5f ? 4 : a < 3.5f ? 5 : a < 5.f ? 6 : 7;
}
// tile blockIdx.x (8 rows) of the BF16T matrix; out null: its largest |w| into top
__global__ void k_head_q4(const uint8_t* in, int K, float s2, uint8_t* out, float* top) {
  __shared__ float mx[256];
  const int tile = blockIdx.x, tid = threadIdx.x, G = K / 16;
  mx[tid] = 0.f;
  for (int i = tid; i < 8 * G; i += 256) {
    const int g = i / G, k = (i % G) * 16, j = k / 64, t = (k % 64) / 16, lane = 4 * g + t;
    const uint8_t* src = in + ((size_t)tile * (K / 64) + j) * 1024 + 16 * lane;
    float w[16], m = 0.f;
    for (int e = 0; e < 16; ++e) {
      w[e] = __uint_as_float((uint32_t)reinterpret_cast<const uint16_t*>(src + 512 * (e >> 3))[e & 7] << 16);
      m = fmaxf(m, fabsf(w[e]));
    }
    mx[tid] = fmaxf(mx[tid], m);
    if (!out) continue;
    int hi = 1;
    while (hi < 126 && e4m3(hi) * s2 * 6.f < m) ++hi;
    int best = hi;
    float err = INFINITY;
    for (int c = hi; c >= 1 && c > hi - 8; --c) {
      const float s = e4m3(c) * s2;
      float q = 0.f;
      for (int e = 0; e < 16; ++e) {
        const float a = fabsf(w[e]), d = a - kQ4[q4_code(a / s)] * s;
        q += d * d;
      }
      if (q < err) err = q, best = c;
    }
    const float s = e4m3(best) * s2;
    uint8_t* blk = out + ((size_t)tile * (K / 512) + k / 512) * ::glm::kNvfp4Blk;
    const int jj = (k % 512) / 128, q = (k % 128) / 64;
    for (int e = 0; e < 16; e += 2) {
      const int a = q4_code(fabsf(w[e]) / s) | (w[e] < 0.f ? 8 : 0), b = q4_code(fabsf(w[e + 1]) / s) | (w[e + 1] < 0.f ? 8 : 0);
      blk[512 * jj + 16 * lane + 8 * q + e / 2] = (uint8_t)(a | b << 4);
    }
    blk[2048 + 8 * lane + 2 * jj + q] = (uint8_t)best;
  }
  if (out) return;
  __syncthreads();
  for (int o = 128; o; o >>= 1) {
    if (tid < o) mx[tid] = fmaxf(mx[tid], mx[tid + o]);
    __syncthreads();
  }
  if (tid == 0) top[tile] = mx[0];
}
}  // namespace

void Model::Impl::make_draft_head() {
  if (!opt.drafts || !opt.draft_head_q4 || head.fmt != ::glm::WFmt::kBF16T) return;
  const int tiles = head.n / 8;
  float* top = dalloc<float>(tiles);
  uint8_t* out = dalloc<uint8_t>(::glm::weight_bytes(::glm::WFmt::kNVFP4, head.n, head.k));
  k_head_q4<<<tiles, 256, 0, st>>>(static_cast<const uint8_t*>(head.w), head.k, 1.f, nullptr, top);
  std::vector<float> h(tiles);
  CUDA_CHECK(cudaMemcpyAsync(h.data(), top, tiles * 4, cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  const float s2 = *std::max_element(h.begin(), h.end()) / 6.f / 448.f;
  if (!(s2 > 0.f) || !std::isfinite(s2)) die("model: the head's largest weight, %g", s2 * 6 * 448);
  k_head_q4<<<tiles, 256, 0, st>>>(static_cast<const uint8_t*>(head.w), head.k, s2, out, top);
  CUDA_CHECK(cudaStreamSynchronize(st));
  dhead = head, dhead.fmt = ::glm::WFmt::kNVFP4, dhead.w = out, dhead.s2[0] = dhead.s2[1] = s2;
}

void Model::Impl::mtp_top1(int n, const uint16_t* xn_rows) {
  const bool P = pdl();
  ::glm::GemvSeg s;
  s = (dhead.w ? dhead : head).seg(logits, kVocabRank);
  ::glm::gemv(xn_rows, kDim, n, kDim, &s, 1, ::glm::GemvOut::kF32, 1, st, P);
  ops::local_top1(logits, n, rank * kVocabRank, m_cand, st, P);
  comm::glm::topk_exchange(ch, m_cand, m_best, n, 2, st, P);
}

// prefill's one-row step (prefill.cu): one session, Options::drafts passes
void Model::Impl::drafts(int R, uint32_t flags, Sink* sink) { drafts(R, 1, opt.drafts, flags, sink, true); }

namespace {
constexpr uint32_t kFlagMtpAll = 1u << 16;  // mtp_forced: pass 1's greedy draft of every row into m_best
}

void Model::Impl::drafts(int R, int nsess, int passes, uint32_t flags, Sink* sink, bool publish) {
  const bool P = pdl();
  in_mtp = true;
  // pass 1, every row
  ops::mtp_tokens(in_d, fb, R, m_tok, m_pos, m_sel, m_acc, st, P);
  embed_rows(m_tok, m_pos, R, true, hfin);
  mtp_project(R, hfin, xn, m_x12, m_h);
  if (flags & kFlagDump) dump_rows(sink, kMtpLayer, "x", m_pos, R, m_h, kEmbRow);  // the layer's input
  ::glm::rmsnorm(m_h, kDim, lw[kMtpLayer].attn_norm, ::glm::kNormEps, kDim, m_xn, kDim, R, st, P);
  layer(kMtpPass, R, m_pos, in_d->rr, in_d->slot, m_h, m_xn, m_keys, m_nk, nullptr, nullptr, mtp.head_norm, true, sink, flags);
  if (flags & (kFlagMtpLogits | kFlagMtpAll)) {  // eager: every row's head (the golden format's mtp/ rows)
    ::glm::GemvSeg s;
    s = head.seg(logits, kVocabRank);
    ::glm::gemv(m_xn, kDim, R, kDim, &s, 1, ::glm::GemvOut::kF32, 1, st, P);
    if (flags & kFlagMtpLogits) gather_logits(sink, logits, m_pos, R, true);
    if (flags & kFlagMtpAll) {
      ops::local_top1(logits, R, rank * kVocabRank, m_cand, st, P);
      comm::glm::topk_exchange(ch, m_cand, m_best, R, 2, st, P);
      CUDA_CHECK(cudaMemcpyAsync(m_all, m_best, (size_t)R * 2 * sizeof(comm::glm::Cand), cudaMemcpyDeviceToDevice, st));
    }
  }
  // the chain: a row a session, from its chain row
  ops::mtp_select(in_d, m_sel, nsess, m_pos, m_h, m_xn, m_topk, c_h, c_xn, c_topk, c_pos, c_slot, c_rr, st, P);
  ops::pick_keys(m_sel, m_keys, m_nk, c_keys, c_nk, nsess, st, P);
  chain(nsess, 0, 1);
  if (passes > 1 || publish) chain(nsess, 1, passes, publish);
  in_mtp = false;
}

// passes from .. to - 1 of the chain, then the step's publish: after the first pass nothing depends on the step's rows, so
// the later ones are a graph of their own, the same after every step
void Model::Impl::chain(int nsess, int from, int to, bool publish) {
  const bool P = pdl();
  in_mtp = true;
  for (int k = from; k < to; ++k) {
    if (k > 0) {
      embed_rows(c_tok, c_pos, nsess, true, hfin);
      mtp_project(nsess, hfin, c_h, m_x12, c_h);
      ::glm::rmsnorm(c_h, kDim, lw[kMtpLayer].attn_norm, ::glm::kNormEps, kDim, c_xn, kDim, nsess, st, P);
      layer(kMtpPass, nsess, c_pos, c_rr, c_slot, c_h, c_xn, c_keys, c_nk, nullptr, nullptr, mtp.head_norm, false, nullptr, 0);
    }
    mtp_top1(nsess, c_xn);
    ops::mtp_next(m_best, nsess, c_tok, c_pos, c_rr, m_draft + (size_t)k * kMaxSess, m_lead + (size_t)k * kMaxSess, st, P);
    mark(kKMtp, kMtpLayer);
  }
  if (publish) ops::publish(out_h, in_d, m_draft, m_lead, m_acc, to, nsess, st, P);
  in_mtp = false;
}

void Model::mtp_forced(int slot, int pos0, int R, const int32_t* next, const uint16_t* hid, int passes, int32_t* draft1,
                       int32_t* chain, Sink* sink) {
  Impl& I = *d_;
  if (!I.bound) die("model: mtp_forced before bind");
  if (R < 1 || R > kMaxRows || passes < 1 || passes > I.opt.drafts || slot < 0 || slot >= I.opt.slots || pos0 < 0 ||
      (size_t)slot * I.stride + pos0 + R + passes > I.pool_positions())
    die("model: mtp_forced(%d, %d, %d, passes %d)", slot, pos0, R, passes);
  drain();
  // a plain step's input: row r at pos0 + r; its next token the next row's input, the last row's from fb
  ops::StepIn in{};
  for (int r = 0; r < kMaxRows; ++r) {
    const int q = std::min(r, R - 1);
    in.tokens[r] = r >= 1 && r < R ? next[r - 1] : 0, in.pos[r] = in.rr[r] = pos0 + q, in.slot[r] = slot, in.sess[r] = 0;
  }
  in.rows = R, in.nsess = 1, in.spec = 0;
  int32_t fbh[kMaxRows] = {};
  fbh[R - 1] = next[R - 1];
  CUDA_CHECK(cudaMemcpyAsync(I.in_d, &in, sizeof in, cudaMemcpyHostToDevice, I.st));
  CUDA_CHECK(cudaMemcpyAsync(I.fb, fbh, sizeof fbh, cudaMemcpyHostToDevice, I.st));
  CUDA_CHECK(cudaMemcpyAsync(I.xn, hid, (size_t)R * kEmbRow, cudaMemcpyHostToDevice, I.st));
  I.drafts(R, 1, passes, kFlagMtpAll | (sink ? kFlagDump : 0u), sink, false);  // eager
  std::vector<comm::glm::Cand> c(2 * R);
  std::vector<int32_t> dr((size_t)kMaxDrafts * kMaxSess);
  CUDA_CHECK(cudaMemcpyAsync(c.data(), I.m_all, (size_t)R * 2 * sizeof(comm::glm::Cand), cudaMemcpyDeviceToHost, I.st));
  CUDA_CHECK(cudaMemcpyAsync(dr.data(), I.m_draft, dr.size() * 4, cudaMemcpyDeviceToHost, I.st));
  CUDA_CHECK(cudaStreamSynchronize(I.st));
  for (int r = 0; r < R; ++r) draft1[r] = c[2 * r].i;
  for (int k = 1; k < passes; ++k) chain[k - 1] = dr[(size_t)k * kMaxSess];
  I.pend_pos.at(slot) = -1;
}

}  // namespace glm::model
