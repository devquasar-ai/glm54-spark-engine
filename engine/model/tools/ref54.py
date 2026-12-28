#!/usr/bin/env python3
"""GLM-5.4's forward in plain PyTorch f32 from the checkpoint itself (no engine code, no vLLM), layer by layer: the
reference for local54. ref54.py CKPT TOKENS.i32 OUT [--passes N]
OUT/hidden.f16 [passes][saved rows][6144] f16... rows saved: the first 32 and the last 32; OUT/top1.i32 [rows];
OUT/logits.f32 [saved rows][vocab]; OUT/topk.i32 the last row's top-2048 of layer 6."""
import argparse, json, mmap, os, struct, sys, time
import numpy as np, torch
import torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
POOL = ThreadPoolExecutor(8)
ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("tokens"); ap.add_argument("--round", action="store_true", help="the hidden state rounded to BF16 after every pass: how much rounding alone changes the output"); ap.add_argument("out"); ap.add_argument("--passes", type=int, default=106); ap.add_argument("--last", type=int, default=0, help="long texts: save the last N rows only")
a = ap.parse_args(); torch.set_grad_enabled(False); dev = "cuda"
wm = json.load(open(f"{a.ckpt}/model.safetensors.index.json"))["weight_map"]; files = {}
def pread(fd, n, at):
    b = b"".join(iter_read(fd, n, at)); assert len(b) == n; return b
def iter_read(fd, n, at):
    while n > 0:
        c = os.pread(fd, min(n, 1 << 26), at)
        if not c: return
        yield c; n -= len(c); at += len(c)
def warm(L):  # a layer's tensors into the page cache, ahead of its pass (a checkpoint on a network disk)
    def one(n):
        with open(f"{a.ckpt}/{wm[n]}", "rb") as f:
            h = json.loads(f.read(struct.unpack("<Q", f.read(8))[0])) if wm[n] not in files else files[wm[n]][0]
            o = f.tell() if wm[n] not in files else files[wm[n]][1]; x, y = h[n]["data_offsets"]
            for _ in iter_read(f.fileno(), y - x, o + x): pass
    return [POOL.submit(one, n) for n in wm if f".layers.{L}." in n and ".visual." not in n]
def raw(n):
    f = wm[n]
    if f not in files:
        fd = open(f"{a.ckpt}/{f}", "rb"); h = struct.unpack("<Q", fd.read(8))[0]
        files[f] = (json.loads(fd.read(h)), 8 + h, fd.fileno(), fd)
    h, o, m, _ = files[f]; e = h[n]; x, y = e["data_offsets"]
    return torch.frombuffer(bytearray(pread(m, y - x, o + x)), dtype=torch.uint8).to(dev), e["dtype"], e["shape"]
def t(n):
    b, d, s = raw(n)
    return b.view({"BF16": torch.bfloat16, "F32": torch.float32}[d]).view(s).float()
MAG = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], device=dev)
E4 = torch.tensor([((c & 7) / 512 if c < 8 else (1 + (c & 7) / 8) * 2.0 ** ((c >> 3) - 7)) if c < 128 else float("nan") for c in range(256)], device=dev)
def q4(b):  # NVFP4, or the unquantized checkpoint's own weight
    if b + ".weight_scale_2" not in wm: return t(b + ".weight")
    w, _, s = raw(b + ".weight"); c, _, cs = raw(b + ".weight_scale"); z = t(b + ".weight_scale_2").reshape(-1)[0]
    w = w.view(s).long(); v = MAG[torch.stack([w & 15, w >> 4], -1).view(s[0], -1)]
    return v * E4[c.view(cs).long()].repeat_interleave(16, 1) * z
def rms(x, w=None, eps=1e-5):
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps); return y if w is None else y * w
tok = torch.from_numpy(np.fromfile(a.tokens, np.int32)).long().to(dev); M = len(tok); P = "model.language_model."
pos = torch.arange(M, device=dev).float()
inv = 1.0 / (8e6 ** (torch.arange(0, 64, 2, device=dev).float() / 64)); ang = pos[:, None] * inv[None]; C, S = ang.cos(), ang.sin()
def rope(x):  # [M][...][64], adjacent pairs
    sh = [M] + [1] * (x.dim() - 2) + [32]; c, s = C.view(sh), S.view(sh); u, v = x[..., ::2], x[..., 1::2]
    return torch.stack([u * c - v * s, u * s + v * c], -1).flatten(-2)
causal = torch.ones(M, M, dtype=torch.bool, device=dev).tril(); window = causal & ~torch.ones(M, M, dtype=torch.bool, device=dev).tril(-128)
save = list(range(M - a.last, M)) if a.last else list(range(min(32, M))) + list(range(max(32, M - 32), M)); sv = torch.tensor(save, device=dev)
emb = raw(P + "embed_tokens.weight")[0].view(torch.bfloat16).view(154880, 6144)
h = emb[tok].float(); del emb
allowed, kv0, hid = causal, {}, []
order = [(l, -1) for l in range(26)] + [(l, c) for c in (0, 1) for l in range(26, 54)] + [(l, -1) for l in range(54, 78)]
beta = ci = None; t0 = time.time(); os.makedirs(a.out, exist_ok=True)
for i, (L, cyc) in enumerate(order[:a.passes]):
    if "/NAS/" in os.path.abspath(a.ckpt) and i + 1 < len(order): warm(order[i + 1][0])
    if i in (54, 82): h = ci + beta * (h - ci)
    if i in (26, 54):
        g = f"loop_region_gate_1_{cyc}."; beta = torch.sigmoid(rms(h, None, 1.1920929e-7) @ t(g + "weight").view(6144, 1) + t(g + "bias")); ci = h
        if M > 0: print(f"cycle {cyc}: beta first/last {beta[0].item():.4f} {beta[-1].item():.4f}", flush=True)
    p = f"{P}layers.{L}."; A = p + "self_attn."
    x = rms(h, t(p + "input_layernorm.weight"))
    qr = rms(x @ q4(A + "q_a_proj").T, t(A + "q_a_layernorm.weight"), 1e-6)
    ck = x @ q4(A + "kv_a_proj_with_mqa").T
    c, kr = rms(ck[:, :512], t(A + "kv_a_layernorm.weight"), 1e-6), rope(ck[:, 512:])
    if cyc != 1 and (L < 3 or L % 4 == 2) and M > 2048:
        I = A + "indexer."; iq = rope_q = (qr @ t(I + "wq_b.weight").T).view(M, 32, 128); iq = torch.cat([rope(iq[..., :64]), iq[..., 64:]], -1)
        k = F.layer_norm(x @ t(I + "wk.weight").T, (128,), t(I + "k_norm.weight"), t(I + "k_norm.bias"), 1e-6)
        k = torch.cat([rope(k[:, :64]), k[:, 64:]], -1); w = x @ t(I + "weights_proj.weight").T * 32 ** -0.5
        sc = torch.stack([(w[r][:, None] * F.relu(iq[r] @ k.T * 128 ** -0.5)).sum(0) for r in range(2048, M)]).masked_fill(~causal[2048:], -1e30)
        ix = sc.topk(2048, -1).indices if a.last else sc.sort(dim=-1, descending=True, stable=True).indices[:, :2048]; del sc
        allowed = causal.clone(); allowed[2048:] = False; allowed[2048:].scatter_(1, ix, True)
        if L == 6: ix[-1].sort().values.int().cpu().numpy().tofile(a.out + "/topk.i32")
        if cyc == 0: pass
    if cyc == 0: kv0[L] = (c, kr, allowed)
    q = (qr @ q4(A + "q_b_proj").T).view(M, 64, 256); kvb = q4(A + "kv_b_proj").view(64, 448, 512); qrp = rope(q[..., 192:])
    banks = [kv0[L], (c, kr, window)] if cyc == 1 else [(c, kr, allowed)]
    ws = []
    o = torch.empty(M, 64, 256, device=dev)
    for hd in range(64):
        vals = torch.cat([cc for cc, _, _ in banks])
        for r0 in range(0, M, 6144):
            R = slice(r0, r0 + 6144)
            s = torch.cat([((q[R, hd, :192] @ kvb[hd, :192] @ cc.T + qrp[R, hd] @ kk.T) / 16).masked_fill_(~m[R], float("-inf")) for cc, kk, m in banks], 1)
            o[R, hd] = s.softmax(-1) @ vals @ kvb[hd, 192:].T
    h = h + o.flatten(1) @ q4(A + "o_proj").T
    x = rms(h, t(p + "post_attention_layernorm.weight")); m = p + "mlp."
    mlp = lambda b, x: (F.silu(x @ q4(b + "gate_proj").T) * (x @ q4(b + "up_proj").T)) @ q4(b + "down_proj").T
    if L < 3: h = h + mlp(m, x)
    else:
        y = mlp(m + "shared_experts.", x); g = torch.sigmoid(x @ t(m + "gate.weight").T)
        e = (g + t(m + "gate.e_score_correction_bias")).topk(8, -1).indices; w = g.gather(1, e); w = w / w.sum(-1, keepdim=True) * 2.5
        for ex in e.unique().tolist():
            r, j = (e == ex).nonzero(as_tuple=True); y.index_add_(0, r, mlp(f"{m}experts.{ex}.", x[r]) * w[r, j][:, None])
        h = h + y
    if a.round: h = h.bfloat16().float()
    hid.append(h[sv].cpu().numpy())
    if i % 20 == 19: print(f"pass {i}, {time.time() - t0:.0f} s", flush=True)
np.stack(hid).astype(np.float32).tofile(a.out + "/hidden.f32"); json.dump({"M": M, "rows": save, "passes": len(hid)}, open(a.out + "/meta.json", "w"))
if a.passes == 106:
    if a.last: h, tok, M = h[sv], tok[sv], len(sv); sv = torch.arange(M, device=dev)
    x = rms(h, t(P + "norm.weight")); top = torch.empty(M, dtype=torch.int32); hd = raw("lm_head.weight")[0].view(torch.bfloat16).view(154880, 6144)
    lg = torch.cat([x @ hd[i:i + 19360].float().T for i in range(0, 154880, 19360)], 1)
    lg.argmax(-1).int().cpu().numpy().tofile(a.out + "/top1.i32"); lg[sv].cpu().numpy().tofile(a.out + "/logits.f32")
    nll = F.cross_entropy(lg[:-1, :154856], tok[1:]).item(); print(f"perplexity of the text {np.exp(nll):.3f}; {time.time() - t0:.0f} s")
