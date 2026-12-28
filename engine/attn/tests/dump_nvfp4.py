#!/usr/bin/env python3
"""Rank 0's slices of real NVFP4 projections of one layer, raw, for nvfp4_tests: dump_nvfp4.py CKPT LAYER OUT.
NAME.w [N][K/2] nibbles, NAME.s [N][K/16] e4m3, NAME.txt: N K s2_even s2_odd."""
import json, os, struct, sys
import numpy as np
ck, L, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
os.makedirs(out, exist_ok=True)
wm = json.load(open(f"{ck}/model.safetensors.index.json"))["weight_map"]
P = f"model.language_model.layers.{L}."
def t(n):
    with open(f"{ck}/{wm[n]}", "rb") as f:
        h = struct.unpack("<Q", f.read(8))[0]; e = json.loads(f.read(h))[n]; a, b = e["data_offsets"]
        f.seek(8 + h + a); r = f.read(b - a)
    return np.frombuffer(r, np.float32 if e["dtype"] == "F32" else np.uint8).reshape(e["shape"])
def g(n): return t(P + n + ".weight"), t(P + n + ".weight_scale"), float(t(P + n + ".weight_scale_2").reshape(-1)[0])
def put(name, w, s, a, b=None):
    np.ascontiguousarray(w).tofile(f"{out}/{name}.w"); np.ascontiguousarray(s).tofile(f"{out}/{name}.s")
    open(f"{out}/{name}.txt", "w").write(f"{w.shape[0]} {w.shape[1]*2} {a!r} {(a if b is None else b)!r}\n")
w, s, a = g("self_attn.q_a_proj"); put("q_a", w[:512], s[:512], a)
w, s, a = g("self_attn.kv_a_proj_with_mqa"); put("kv_a", w[:144], s[:144], a)
w, s, a = g("self_attn.q_b_proj"); put("q_b", w[:4096], s[:4096], a)
w, s, a = g("self_attn.o_proj"); put("o", w[:, :2048], s[:, :256], a)
w, s, a = g("self_attn.kv_b_proj"); i = np.concatenate([np.arange(448*h+192, 448*h+448) for h in range(16)]); put("w_uv", w[i], s[i], a)
m, I = ("mlp.", 3072) if L < 3 else ("mlp.shared_experts.", 512)
(gw, gs, ga), (uw, us, ua), (dw, ds, da) = g(m+"gate_proj"), g(m+"up_proj"), g(m+"down_proj")
il = lambda x, y: np.stack([x[:I], y[:I]], 1).reshape(2*I, -1)
put("gate_up", il(gw, uw), il(gs, us), ga, ua); put("down", dw[:, :I//2], ds[:, :I//16], da)
