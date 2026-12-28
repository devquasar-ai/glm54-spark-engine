#!/usr/bin/env python3
"""GLM-5.4-NVFP4 -> the engine's four rank files (.glw, glw.h), experts included, in one parallel pass.

    python3 -I glm54.py --ckpt DIR --out DIR [--jobs 16] [--layers 0 3 30 ...] [--plan]

--layers: a test file with only those layers (and the globals). Nothing is requantised: nibbles and scales are cut and
re-tiled (experts/layout.h pack_nvfp4), every packed matrix is unpacked again and compared with its source slice. The
one derived form is W_UK^T, in BF16 (transposed, its scales would run along the wrong axis):
bf16_rne(f32(e2m1 * e4m3) * weight_scale_2). The vision tower is listed as not converted.
"""
import argparse, concurrent.futures as cf, hashlib, json, os, re, struct, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "..", "attn", "tools"))
import numpy as np  # noqa: E402

import glw  # noqa: E402
import pack as attn_pack  # noqa: E402
import sources  # noqa: E402
from glw import BF16, F32, U8, COLS, D, GLOBAL, MTP, NATURAL, NVFP4_TILE, RECUT, REPLICATED, ROWS, TP, Out  # noqa: E402

sources.DT["F8_E4M3"] = np.uint8
BLK = 2304
P = "model.language_model."
E = glw.N_EXPERTS
MATDESC = struct.Struct("<QfI12I")
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def e4m3_table():
    t = np.empty(256, np.float32)
    for c in range(256):
        e, m = c >> 3 & 15, c & 7
        v = m / 8 * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
        t[c] = np.nan if c & 127 == 127 else -v if c & 128 else v
    return t


E4M3 = e4m3_table()


# ---- NVFP4 pieces: (w [N][K/2] u8, s [N][K/16] u8, s2) -----------------------------------------------------------
def tile(w, s):
    N, K = w.shape[0], w.shape[1] * 2
    B = K // 512
    if N % 8 or K % 512 or s.shape != (N, K // 16):
        raise SystemExit(f"NVFP4 piece [{N}][{K}], scales {s.shape}")
    if ((s & 127) == 127).any() or (s & 128).any():
        raise SystemExit("a NaN or negative NVFP4 scale")
    out = np.empty((N // 8, B, BLK), np.uint8)
    out[:, :, :2048] = w.reshape(N // 8, 8, B, 4, 2, 4, 8).transpose(0, 2, 3, 1, 5, 4, 6).reshape(N // 8, B, 2048)
    out[:, :, 2048:] = s.reshape(N // 8, 8, B, 4, 2, 4).transpose(0, 2, 1, 5, 3, 4).reshape(N // 8, B, 256)
    return out


def untile(t, N, K):
    """The inverse, by layout.h's byte formulas (indices, not tile()'s transposes)."""
    global _IDX
    key = (N, K)
    if key not in _IDX:
        n = np.arange(8)[:, None]
        kb = np.arange(0, 512, 2)[None]  # a byte's even k in the block
        lane = 4 * n + kb // 16 % 4
        a = 512 * (kb // 128) + 16 * lane + 8 * (kb // 64 % 2) + kb % 16 // 2
        ks = np.arange(0, 512, 16)[None]
        b = 2048 + 8 * (4 * n + ks // 16 % 4) + 2 * (ks // 128) + ks // 64 % 2
        _IDX[key] = (a, b)
    a, b = _IDX[key]
    w = t[:, :, a].transpose(0, 2, 1, 3).reshape(N, K // 2)
    return w, t[:, :, b].transpose(0, 2, 1, 3).reshape(N, K // 16)


_IDX = {}


def checked_tile(w, s):
    w, s = np.ascontiguousarray(w), np.ascontiguousarray(s)
    t = tile(w, s)
    a, b = untile(t, w.shape[0], w.shape[1] * 2)
    if not (np.array_equal(a, w) and np.array_equal(b, s)):
        raise SystemExit("a tiled matrix does not unpack to its source")
    return t


def dequant_bf16(w, s, s2):
    nib = np.empty((w.shape[0], w.shape[1] * 2), np.uint8)
    nib[:, 0::2], nib[:, 1::2] = w & 15, w >> 4
    v = E2M1[nib] * np.repeat(E4M3[s], 16, 1) * np.float32(s2)
    u = v.view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


class Reader:
    def __init__(self, ck):
        self.ck, self.c = ck, {}

    def get(self, n):
        if n not in self.c:
            self.c[n] = self.ck.get(n)[0]
        return self.c[n]

    def q4(self, base):
        s2 = float(self.get(base + ".weight_scale_2").reshape(-1)[0])
        if not (0 < s2 < float("inf")):
            raise SystemExit(f"{base}: weight_scale_2 {s2}")
        return self.get(base + ".weight"), self.get(base + ".weight_scale"), s2


class Unit:
    """outs(r) -> [Out]; build(R, r) -> {name: array or (array, (s2 even, s2 odd))}; srcs: checkpoint names."""

    def __init__(self, name, srcs, outs, build):
        self.name, self.srcs, self.outs, self.build = name, srcs, outs, build


def q4n(b):
    return [b + ".weight", b + ".weight_scale", b + ".weight_scale_2"]


def oq4(name, N, K, L, kind, src, sl):
    return Out(name, U8, (N // 8, K // 512, BLK), L, NVFP4_TILE, kind, 0, (1, 16), [s[len(P):] for s in src], sl)


def ob(name, shape, L, src, kind=REPLICATED, sl="", tiled=False):
    return Out(name, BF16, shape, L, glw.BF16_TILE if tiled else NATURAL, kind, 0, (0, 0),
               [s[len(P):] if s.startswith(P) else s for s in src], sl)


def global_units():
    vr = glw.VOCAB // TP
    us = []
    for nm, src, t in (("embed.weight", P + "embed_tokens.weight", False), ("head.weight", "lm_head.weight", True)):
        def build(R, r, nm=nm, src=src, t=t):
            w = R.ck.get_rows(src, vr * r, vr * (r + 1))[0]
            return {nm: attn_pack.bf16_tiles(w) if t else w}
        us.append(Unit(nm, [src], lambda r, nm=nm, src=src, t=t: [ob(nm, (vr, D), GLOBAL, [src], ROWS, f"[{vr * r},+{vr})", t)],
                       build))
    G = [f"loop_region_gate_1_{i}." for i in (0, 1)]

    def g_outs(r):
        o = [ob("norm.weight", (D,), GLOBAL, [P + "norm.weight"])]
        for i in (0, 1):
            o += [ob(f"loop.gate{i}.weight", (D,), GLOBAL, [G[i] + "weight"]),
                  ob(f"loop.gate{i}.bias", (1,), GLOBAL, [G[i] + "bias"])]
        return o + [Out("rope.table", glw.U32, (1 << 20, 32), kind=glw.GENERATED, sources=["attn/tools/rope_table.py"],
                        slice_="[pos][32] bf16 cos | bf16 sin << 16")]

    def g_build(R, r):
        if "rope" not in R.c:
            import rope_table
            R.c["rope"] = rope_table.table(1 << 20)
        d = {"norm.weight": R.get(P + "norm.weight"), "rope.table": R.c["rope"]}
        for i in (0, 1):
            d[f"loop.gate{i}.weight"] = R.get(G[i] + "weight").reshape(-1)
            d[f"loop.gate{i}.bias"] = R.get(G[i] + "bias")
        return d
    us.append(Unit("globals", [P + "norm.weight"] + [g + s for g in G for s in ("weight", "bias")], g_outs, g_build))
    return us


def full_layer(L):
    return L == MTP or max(L - 2, 0) % 4 == 0


def attn_unit(L):
    p, ln, full = f"{P}layers.{L}.", f"layers.{L}.", full_layer(L)
    a = p + "self_attn."
    qa, kva, qb, kvb, op = (a + x for x in ("q_a_proj", "kv_a_proj_with_mqa", "q_b_proj", "kv_b_proj", "o_proj"))
    norms = {"attn_norm.weight": (p + "input_layernorm.weight", D), "ffn_norm.weight": (p + "post_attention_layernorm.weight", D),
             "attn.q_norm.weight": (a + "q_a_layernorm.weight", 2048), "attn.kv_norm.weight": (a + "kv_a_layernorm.weight", 512)}
    ix = a + "indexer."
    if full:
        norms.update({"indexer.k_norm.weight": (ix + "k_norm.weight", 128), "indexer.k_norm.bias": (ix + "k_norm.bias", 128)})
    srcs = sum((q4n(x) for x in (qa, kva, qb, kvb, op)), []) + [n for n, _ in norms.values()]
    if full:
        srcs += [ix + x for x in ("wk.weight", "wq_b.weight", "weights_proj.weight")]

    def outs(r):
        o = [ob(ln + k, (n,), L, [s]) for k, (s, n) in norms.items()]
        o += [oq4(ln + "attn.q_a.weight", 512, D, L, ROWS, q4n(qa)[:1], f"rows [{512 * r},+512)"),
              oq4(ln + "attn.kv_a.weight", 144, D, L, RECUT, q4n(kva)[:1], f"rows [{128 * r},+128) [{512 + 16 * r},+16)")]
        if full:
            o.append(ob(ln + "indexer.wk.weight", (32, D), L, [ix + "wk.weight"], ROWS, f"rows [{32 * r},+32)", True))
        o += [oq4(ln + "attn.q_b.weight", 4096, 2048, L, ROWS, q4n(qb)[:1], f"rows [{4096 * r},+4096)"),
              ob(ln + "attn.w_uk.weight", (8192, 192), L, q4n(kvb)[:1], RECUT, "rows 448H..+192 transposed, dequantised", True),
              oq4(ln + "attn.w_uv.weight", 4096, 512, L, RECUT, q4n(kvb)[:1], "rows 448H+192..+256"),
              oq4(ln + "attn.o_proj.weight", D, 4096, L, COLS, q4n(op)[:1], f"cols [{4096 * r},+4096)")]
        if full:
            o += [ob(ln + "indexer.wq_b.weight", (1024, 2048), L, [ix + "wq_b.weight"], ROWS, f"rows [{1024 * r},+1024)", True),
                  ob(ln + "indexer.weights_proj.weight", (8, D), L, [ix + "weights_proj.weight"], ROWS, f"rows [{8 * r},+8)")]
        return o

    def build(R, r):
        d = {ln + k: R.get(s) for k, (s, _) in norms.items()}
        w, s, z = R.q4(qa)
        d[ln + "attn.q_a.weight"] = checked_tile(w[512 * r:512 * r + 512], s[512 * r:512 * r + 512]), (z, z)
        w, s, z = R.q4(kva)
        i = np.r_[128 * r:128 * r + 128, 512 + 16 * r:528 + 16 * r]
        d[ln + "attn.kv_a.weight"] = checked_tile(w[i], s[i]), (z, z)
        w, s, z = R.q4(qb)
        d[ln + "attn.q_b.weight"] = checked_tile(w[4096 * r:4096 * r + 4096], s[4096 * r:4096 * r + 4096]), (z, z)
        w, s, z = R.q4(kvb)
        H = range(16 * r, 16 * r + 16)
        d[ln + "attn.w_uk.weight"] = attn_pack.bf16_tiles(np.ascontiguousarray(np.concatenate(
            [dequant_bf16(w[448 * h:448 * h + 192], s[448 * h:448 * h + 192], z).T for h in H])))
        i = np.concatenate([np.arange(448 * h + 192, 448 * h + 448) for h in H])
        d[ln + "attn.w_uv.weight"] = checked_tile(w[i], s[i]), (z, z)
        w, s, z = R.q4(op)
        d[ln + "attn.o_proj.weight"] = checked_tile(w[:, 2048 * r:2048 * r + 2048], s[:, 256 * r:256 * r + 256]), (z, z)
        if full:
            d[ln + "indexer.wk.weight"] = attn_pack.bf16_tiles(np.ascontiguousarray(R.get(ix + "wk.weight")[32 * r:32 * r + 32]))
            d[ln + "indexer.wq_b.weight"] = attn_pack.bf16_tiles(np.ascontiguousarray(R.get(ix + "wq_b.weight")[1024 * r:1024 * r + 1024]))
            d[ln + "indexer.weights_proj.weight"] = R.get(ix + "weights_proj.weight")[8 * r:8 * r + 8]
        return d
    return Unit(f"layer {L} attention", srcs, outs, build)


def mlp_unit(L):
    p, ln = f"{P}layers.{L}.mlp.", f"layers.{L}."
    b, inter, nm = (p, glw.DENSE_INTER // TP, "mlp") if L < 3 else (p + "shared_experts.", glw.SHARED_INTER // TP, "shared")
    g, u, dn = b + "gate_proj", b + "up_proj", b + "down_proj"
    srcs = q4n(g) + q4n(u) + q4n(dn) + ([p + "gate.weight", p + "gate.e_score_correction_bias"] if L >= 3 else [])

    def outs(r):
        o = [oq4(ln + nm + ".gate_up.weight", 2 * inter, D, L, RECUT, [g + ".weight", u + ".weight"],
                 f"rows [{inter * r},+{inter}) interleaved gate/up"),
             oq4(ln + nm + ".down.weight", D, inter, L, COLS, [dn + ".weight"], f"cols [{inter * r},+{inter})")]
        if L >= 3:
            o += [ob(ln + "router.weight", (E, D), L, [p + "gate.weight"]),
                  Out(ln + "router.bias", F32, (E,), L, sources=[(p + "gate.e_score_correction_bias")[len(P):]])]
        return o

    def build(R, r):
        a = inter * r
        (gw, gs, gz), (uw, us, uz), (dw, ds, dz) = R.q4(g), R.q4(u), R.q4(dn)
        d = {ln + nm + ".gate_up.weight": (checked_tile(glw.interleave(gw[a:a + inter], uw[a:a + inter]),
                                                        glw.interleave(gs[a:a + inter], us[a:a + inter])), (gz, uz)),
             ln + nm + ".down.weight": (checked_tile(dw[:, a // 2:(a + inter) // 2], ds[:, a // 16:(a + inter) // 16]), (dz, dz))}
        if L >= 3:
            d[ln + "router.weight"], d[ln + "router.bias"] = R.get(p + "gate.weight"), R.get(p + "gate.e_score_correction_bias")
        return d
    return Unit(f"layer {L} mlp", srcs, outs, build)


def mtp_unit():
    p, ln = f"{P}layers.{MTP}.", f"layers.{MTP}.mtp."
    n = {"enorm.weight": p + "enorm.weight", "hnorm.weight": p + "hnorm.weight", "head_norm.weight": p + "shared_head.norm.weight"}
    eh, k = p + "eh_proj.weight", D // TP

    def build(R, r):
        d = {ln + a: R.get(b) for a, b in n.items()}
        d[ln + "eh_proj.weight"] = attn_pack.bf16_tiles(np.ascontiguousarray(R.get(eh)[k * r:k * r + k]))
        return d
    return Unit("MTP extras", [eh] + list(n.values()),
                lambda r: [ob(ln + a, (D,), MTP, [b]) for a, b in n.items()] +
                [ob(ln + "eh_proj.weight", (k, 2 * D), MTP, [eh], ROWS, f"rows [{k * r},+{k})", True)], build)


MB = [512 // 8 * 12 * BLK] * 2 + [D // 8 * BLK]  # gate, up, down
EB = sum(MB)
CH = 32  # experts a unit


def expert_units(L):
    """The descriptor table and experts 0-31, then 32 experts a unit: the layer's entries stay back to back."""
    p, ln = f"{P}layers.{L}.mlp.experts.", f"layers.{L}.experts."
    pr = ("gate_proj", "up_proj", "down_proj")
    us = []
    for e0 in range(0, E, CH):
        es = range(e0, e0 + CH)

        def outs(r, es=es):
            return [Out(ln + str(e), U8, (EB,), L, glw.EXPERT_POOL, RECUT, 0, (0, 0), [f"layers.{L}.mlp.experts.{e}.*"],
                        f"gate, up rows / down cols [{512 * r},+512)", 0) for e in es]

        def build(R, r, es=es):
            d = {}
            for e in es:
                a, b = 512 * r, 512 * r + 512
                g, u, dn = (R.q4(f"{p}{e}.{x}") for x in pr)
                d[ln + str(e)] = np.concatenate([checked_tile(g[0][a:b], g[1][a:b]).reshape(-1),
                                                 checked_tile(u[0][a:b], u[1][a:b]).reshape(-1),
                                                 checked_tile(dn[0][:, a // 2:b // 2], dn[1][:, a // 16:b // 16]).reshape(-1)])
            return d
        us.append(Unit(f"layer {L} experts {e0}", sum((q4n(f"{p}{e}.{x}") for e in es for x in pr), []), outs, build))

    def dbuild(R, r):
        t = b""
        for e in range(E):
            for m in range(3):
                z = float(R.ck.get(f"{p}{e}.{pr[m]}.weight_scale_2")[0].reshape(-1)[0])
                t += MATDESC.pack(e * EB + sum(MB[:m]), z, 0, *[0] * 12)
        return {ln + "desc": np.frombuffer(t, np.uint8).reshape(E, 3, 64)}
    desc = Unit(f"layer {L} descriptors", [], lambda r: [Out(ln + "desc", U8, (E, 3, 64), L, NATURAL, RECUT, 0, (0, 0),
                [f"layers.{L}.mlp.experts.*.weight_scale_2"], "gx::MatDesc [256][gate, up, down]", 0)], dbuild)
    return [desc] + us


def plan(layers):
    us = global_units()
    for L in layers:
        us += [attn_unit(L), mlp_unit(L)] + ([mtp_unit()] if L == MTP else [])
    for L in layers:
        if L >= 3:
            us += expert_units(L)
    return us


_S = {}


def _init(ckpt, layers, paths, offs):
    _S.update(ck=sources.Checkpoint(ckpt), us=plan(layers), fd=[os.open(p, os.O_WRONLY) for p in paths], offs=offs)


def _run(i):
    u, R, rec = _S["us"][i], Reader(_S["ck"]), []
    for r in range(TP):
        built = u.build(R, r)
        outs = {o.name: o for o in u.outs(r)}
        if set(built) != set(outs):
            raise SystemExit(f"{u.name}: built {sorted(set(built) ^ set(outs))[:4]} not as planned")
        for n, x in built.items():
            arr, s2 = x if isinstance(x, tuple) else (x, (0.0, 0.0))
            o = outs[n]
            if arr.dtype != glw.NP_DTYPE[o.dtype] or tuple(arr.shape) != o.shape:
                raise SystemExit(f"{n}: built {arr.dtype} {arr.shape}, planned {o.shape}")
            b = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
            pad = bytes(glw.align_up(b.size) - b.size)
            off = _S["offs"][r][n]
            for y, at in ((memoryview(b), off), (memoryview(pad), off + b.size)):
                while len(y):
                    k = os.pwrite(_S["fd"][r], y, at)
                    y, at = y[k:], at + k
            rec.append((r, n, glw.crc32c(b), s2))
    return i, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--layers", type=int, nargs="+")
    ap.add_argument("--plan", action="store_true")
    a = ap.parse_args()
    glw._check_crc()
    layers = sorted(set(a.layers)) if a.layers else list(range(glw.N_LAYERS + 1))
    ck = sources.Checkpoint(a.ckpt)
    us = plan(layers)
    used = [n for u in us for n in u.srcs]
    uset = set(used)
    if len(uset) != len(used):
        raise SystemExit("a tensor is a source of two units")
    missing = [n for n in used if n not in ck]
    left = [n for n in ck.names() if n not in uset]
    vis = [n for n in left if "visual" in n]
    other = [n for n in left if "visual" not in n]
    if missing or (other and not a.layers):
        raise SystemExit(f"missing {missing[:4]}; in no unit {other[:4]} ({len(other)})")
    print(f"{len(used)} source tensors in {len(us)} units; not converted: {len(vis)} vision tensors", flush=True)
    lay = [glw.layout_rank(us, r) for r in range(TP)]
    print("rank files: " + ", ".join(f"{x[3] / 2**30:.2f}" for x in lay) + " GiB", flush=True)
    if a.plan:
        return
    os.makedirs(a.out, exist_ok=True)
    paths = [os.path.join(a.out, f"rank{r}.glw") for r in range(TP)]
    tmps = [p + ".tmp" for p in paths]
    for r, t in enumerate(tmps):
        fd = os.open(t, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
        os.posix_fallocate(fd, 0, lay[r][3])
        os.close(fd)
    by = [{o.name: o for o in x[0]} for x in lay]
    offs = [{n: o.offset for n, o in m.items()} for m in by]
    t0, done, crc = time.time(), 0, [{} for _ in range(TP)]
    with cf.ProcessPoolExecutor(a.jobs, initializer=_init, initargs=(a.ckpt, layers, tmps, offs)) as ex:
        fs = [ex.submit(_run, i) for i in range(len(us))]
        for f in cf.as_completed(fs):
            _, rec = f.result()
            for r, n, c, s2 in rec:
                crc[r][n] = c
                by[r][n].s2 = s2
            done += 1
            if done % 64 == 0 or done == len(us):
                print(f"  {done}/{len(us)} units, {time.time() - t0:.0f} s", flush=True)
    tool = hashlib.sha256(b"".join(open(os.path.join(ROOT, f), "rb").read() for f in ("glm54.py", "glw.py"))).hexdigest()[:16]
    for r in range(TP):
        outs, toc_off, data_off, fb = lay[r]
        toc = b"".join(o.entry(crc[r][o.name]) for o in outs)
        hdr = glw.HDR.pack(glw.MAGIC, glw.VERSION, glw.HDR_BYTES, r, TP, len(outs), glw.ENT_BYTES, toc_off, data_off,
                           fb - data_off, fb, glw.ALIGN, glw.crc32c(toc), b"GLM-5.4-NVFP4", ck.index_sha.encode(),
                           time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()).encode(), tool.encode())
        fd = os.open(tmps[r], os.O_RDWR)
        os.pwrite(fd, toc, toc_off)
        os.pwrite(fd, hdr + bytes(glw.HDR_BYTES - len(hdr)), 0)
        os.fsync(fd)
        os.close(fd)
        os.rename(tmps[r], paths[r])
    print(f"done, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
