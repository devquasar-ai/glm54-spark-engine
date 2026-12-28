#!/usr/bin/env python3
"""The four rank files against the checkpoint: every source tensor is put together again from the ranks' pieces and
compared byte for byte. Shares nothing with glm54.py but the container reader: tiles are read element by element
address (layout.h's formulas), and the cuts are written out again here.

    python3 -I verify54.py --ckpt DIR --glw DIR [--experts 1500 | all] [--jobs 16] [--seed 1]

Also: every tensor's CRC (--crc), offsets inside the file and not overlapping, descriptors, weight_scale_2.
"""
import argparse, concurrent.futures as cf, os, random, struct, sys, time
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import glw, sources  # noqa: E402
sources.DT["F8_E4M3"] = np.uint8
G = {}


def init(ckpt, d):
    G["ck"] = sources.Checkpoint(ckpt)
    G["f"] = []
    for r in range(4):
        p = f"{d}/rank{r}.glw"
        _, e, _ = glw.read_toc(p)
        G["f"].append((np.memmap(p, np.uint8, "r"), {x["name"]: x for x in e}))


def raw(r, n):
    m, t = G["f"][r]
    e = t[n]
    return m[e["offset"]:e["offset"] + e["bytes"]], e


def q4(b, N, K):  # nibbles [N][K], scales [N][K/16] by address
    n, k = np.arange(N)[:, None], np.arange(K)[None]
    blk = ((n // 8) * (K // 512) + k // 512) * 2304
    l = 4 * (n % 8) + k // 16 % 4
    v = b[blk + 512 * (k // 128 % 4) + 16 * l + 8 * (k // 64 % 2) + k % 16 // 2]
    nib = (v >> (4 * (k & 1)).astype(np.uint8)) & 15
    s = b[blk + 2048 + 8 * l + 2 * (k // 128 % 4) + k // 64 % 2]
    if not (s.reshape(N, -1, 16) == s.reshape(N, -1, 16)[:, :, :1]).all():
        raise SystemExit("scales")
    return nib, s[:, ::16]


def b16t(b, N, K):
    w = np.frombuffer(b, np.uint16)
    n, k = np.arange(N)[:, None], np.arange(K)[None]
    return w[((n // 8 * (K // 64) + k // 64) * 2 + k % 16 // 8) * 256 + (4 * (n % 8) + k % 64 // 16) * 8 + k % 8]


def src(n):
    return G["ck"].get(n)[0]


def src4(b):
    w = src(b + ".weight")
    nib = np.empty((w.shape[0], w.shape[1] * 2), np.uint8)
    nib[:, ::2], nib[:, 1::2] = w & 15, w >> 4
    return nib, src(b + ".weight_scale"), float(src(b + ".weight_scale_2").reshape(-1)[0])


def eq(a, b, what):
    if a.shape != b.shape or not np.array_equal(a, b):
        raise SystemExit(f"DIFFERENT: {what} {a.shape} {b.shape}")


def f32(c):  # e4m3
    e, m = (c >> 3 & 15).astype(np.int32), (c & 7).astype(np.float64)
    return np.where(e == 0, m / 512, (8 + m) * np.exp2(e - 10.0))


def layer(L):
    n = 0
    P, o = f"model.language_model.layers.{L}.", f"layers.{L}."
    a = P + "self_attn."

    def quad(name, N, K, base, put, par=None):
        nonlocal n
        nb, sc, z = src4(base)
        x, y = np.full(nb.shape, 255, np.uint8), np.full(sc.shape, 255, np.uint8)
        for r in range(4):
            b, e = raw(r, name)
            if e["layout"] != glw.NVFP4_TILE or e["s2"][par or 0] != z or (par is None and e["s2"][1] != z):
                raise SystemExit(f"{name}: layout {e['layout']}, s2 {e['s2']} {z}")
            put(x, y, *q4(b, N, K), r)
        return nb, sc, z, x, y

    def rows(k):
        def f(x, y, v, s, r):
            x[k * r:k * r + k], y[k * r:k * r + k] = v, s
        return f

    def cols(k):
        def f(x, y, v, s, r):
            x[:, k * r:k * r + k], y[:, k // 16 * r:k // 16 * (r + 1)] = v, s
        return f

    def full(name, N, K, base, put):
        nonlocal n
        nb, sc, _, x, y = quad(name, N, K, base, put)
        eq(x, nb, name), eq(y, sc, name + " scales")
        n += 1
    full(o + "attn.q_a.weight", 512, 6144, a + "q_a_proj", rows(512))
    full(o + "attn.q_b.weight", 4096, 2048, a + "q_b_proj", rows(4096))
    full(o + "attn.o_proj.weight", 6144, 4096, a + "o_proj", cols(4096))

    def kva(x, y, v, s, r):
        for i in range(144):
            t = 128 * r + i if i < 128 else 512 + 16 * r + i - 128
            x[t], y[t] = v[i], s[i]
    full(o + "attn.kv_a.weight", 144, 6144, a + "kv_a_proj_with_mqa", kva)

    def uv(x, y, v, s, r):
        for h in range(16):
            t = (16 * r + h) * 448 + 192
            x[t:t + 256], y[t:t + 256] = v[256 * h:256 * h + 256], s[256 * h:256 * h + 256]
    nb, sc, z, x, y = quad(o + "attn.w_uv.weight", 4096, 512, a + "kv_b_proj", uv)
    m = np.arange(28672) % 448 >= 192
    eq(x[m], nb[m], "w_uv"), eq(y[m], sc[m], "w_uv scales")
    mag = np.array([0, .5, 1, 1.5, 2, 3, 4, 6])
    val = np.where(nb & 8, -1.0, 1.0) * mag[nb & 7] * np.repeat(f32(sc), 16, 1) * z
    for r in range(4):
        u = b16t(raw(r, o + "attn.w_uk.weight")[0], 8192, 192)
        g = (u.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        for h in range(16):
            w = val[(16 * r + h) * 448:(16 * r + h) * 448 + 192].T
            if (np.abs(g[512 * h:512 * h + 512] - w) > np.abs(w) * 2.0 ** -8 * 1.0001).any():
                raise SystemExit(f"layer {L}: w_uk")
    n += 2
    d, k = (P + "mlp.", 3072) if L < 3 else (P + "mlp.shared_experts.", 512)
    nm = o + ("mlp" if L < 3 else "shared")
    for par, pr in enumerate(("gate_proj", "up_proj")):
        def il(x, y, v, s, r):
            x[k * r:k * r + k], y[k * r:k * r + k] = v[par::2], s[par::2]
        nb, sc, z = src4(d + pr)
        x, y = np.full(nb.shape, 255, np.uint8), np.full(sc.shape, 255, np.uint8)
        for r in range(4):
            b, e = raw(r, nm + ".gate_up.weight")
            if e["s2"][par] != z:
                raise SystemExit(f"{nm} s2")
            il(x, y, *q4(b, 2 * k, 6144), r)
        eq(x, nb, nm + pr), eq(y, sc, nm + pr)
        n += 1
    full(nm + ".down.weight", 6144, k, d + "down_proj", cols(k))
    whole = {"attn_norm.weight": P + "input_layernorm.weight", "ffn_norm.weight": P + "post_attention_layernorm.weight",
             "attn.q_norm.weight": a + "q_a_layernorm.weight", "attn.kv_norm.weight": a + "kv_a_layernorm.weight"}
    if L >= 3:
        whole.update({"router.weight": P + "mlp.gate.weight", "router.bias": P + "mlp.gate.e_score_correction_bias"})
    if L < 3 or L == 78 or L % 4 == 2:
        ix = a + "indexer."
        whole.update({"indexer.k_norm.weight": ix + "k_norm.weight", "indexer.k_norm.bias": ix + "k_norm.bias"})
        eq(np.concatenate([b16t(raw(r, o + "indexer.wk.weight")[0], 32, 6144) for r in range(4)]), src(ix + "wk.weight"), "wk")
        eq(np.concatenate([b16t(raw(r, o + "indexer.wq_b.weight")[0], 1024, 2048) for r in range(4)]), src(ix + "wq_b.weight"), "wq_b")
        eq(np.concatenate([np.frombuffer(raw(r, o + "indexer.weights_proj.weight")[0], np.uint16).reshape(8, 6144) for r in range(4)]),
           src(ix + "weights_proj.weight"), "weights_proj")
        n += 3
    if L == 78:
        whole.update({"mtp.enorm.weight": P + "enorm.weight", "mtp.hnorm.weight": P + "hnorm.weight",
                      "mtp.head_norm.weight": P + "shared_head.norm.weight"})
        eq(np.concatenate([b16t(raw(r, o + "mtp.eh_proj.weight")[0], 1536, 12288) for r in range(4)]), src(P + "eh_proj.weight"), "eh")
        n += 1
    for t, s in whole.items():
        for r in range(4):
            eq(np.asarray(raw(r, o + t)[0]), src(s).view(np.uint8).reshape(-1), o + t)
        n += 1
    return n


def expert(L, e):
    P = f"model.language_model.layers.{L}.mlp.experts.{e}."
    gb = 64 * 12 * 2304
    out = {}
    for m, pr in enumerate(("gate_proj", "up_proj", "down_proj")):
        nb, sc, z = src4(P + pr)
        got = [q4(raw(r, f"layers.{L}.experts.{e}")[0][gb * m:], *((512, 6144) if m < 2 else (6144, 512))) for r in range(4)]
        eq(np.concatenate([g[0] for g in got], m // 2), nb, P + pr), eq(np.concatenate([g[1] for g in got], m // 2), sc, P + pr)
        out[m] = z
    for r in range(4):
        d = raw(r, f"layers.{L}.experts.desc")[0].tobytes()
        e0, me = G["f"][r][1][f"layers.{L}.experts.0"], G["f"][r][1][f"layers.{L}.experts.{e}"]
        for m in range(3):
            off, s2, fmt = struct.unpack_from("<QfI", d, (e * 3 + m) * 64)
            if off + e0["offset"] != me["offset"] + gb * m or s2 != out[m] or fmt != 0 or me["fmt"] != 0:
                raise SystemExit(f"descriptor {L} {e} {m}")
    return 3


def glob(_):
    v = 38720
    for nm, s, f in (("embed.weight", "model.language_model.embed_tokens.weight", 0), ("head.weight", "lm_head.weight", 1)):
        w = src(s)
        for r in range(4):
            b = raw(r, nm)[0]
            for i in range(0, v, 4840):  # in parts: address tables of the whole matrix are large
                p = b[i * 12288:(i + 4840) * 12288]
                eq(b16t(p, 4840, 6144) if f else np.frombuffer(p, np.uint16).reshape(-1, 6144), w[v * r + i:v * r + i + 4840], nm)
    for r in range(4):
        eq(np.asarray(raw(r, "norm.weight")[0]), src("model.language_model.norm.weight").view(np.uint8), "norm")
        for i in "01":
            for x in ("weight", "bias"):
                eq(np.asarray(raw(r, f"loop.gate{i}.{x}")[0]), src(f"loop_region_gate_1_{i}.{x}").view(np.uint8).reshape(-1), "gate")
    return 7


def crc(r, names):
    for n in names:
        b, e = raw(r, n)
        if glw.crc32c(np.ascontiguousarray(b)) != e["crc"]:
            raise SystemExit(f"rank {r} {n}: CRC")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--glw", required=True)
    ap.add_argument("--experts", default="1500")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--crc", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    glw._check_crc()
    tocs = [glw.read_toc(f"{a.glw}/rank{r}.glw") for r in range(4)]
    for r, (h, es, _) in enumerate(tocs):
        end = h["data_offset"]
        for e in es:
            if e["offset"] != end or h["rank"] != r:
                raise SystemExit(f"rank {r} {e['name']}: offset {e['offset']}, expected {end}")
            end = glw.align_up(e["offset"] + e["bytes"])
        if end != h["file_bytes"] or end != os.path.getsize(f"{a.glw}/rank{r}.glw"):
            raise SystemExit("file size")
    Ls = sorted({e["layer"] for e in tocs[0][1] if e["layer"] != glw.GLOBAL})
    ex = [(L, e) for L in Ls if L >= 3 for e in range(256)]
    if a.experts != "all":
        ex = random.Random(a.seed).sample(ex, min(int(a.experts), len(ex)))
    ex.sort()
    with cf.ProcessPoolExecutor(a.jobs, initializer=init, initargs=(a.ckpt, a.glw)) as p:
        fs = [p.submit(glob, 0)] + [p.submit(layer, L) for L in Ls]
        f2 = [p.submit(expert, *x) for x in ex]
        f3 = []
        if a.crc:
            for r in range(4):
                ns = [e["name"] for e in tocs[r][1]]
                f3 += [p.submit(crc, r, ns[i:i + 200]) for i in range(0, len(ns), 200)]
        n, m = sum(f.result() for f in fs), sum(f.result() for f in f2)
        [f.result() for f in f3]
    print(f"OK: {n} projections, norms and globals and {m} expert matrices of {len(Ls)} layers equal the checkpoint"
          f"{', every CRC right' if a.crc else ''} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
