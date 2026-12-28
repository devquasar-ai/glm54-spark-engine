"""GLM-5.4's image encoder as a small process on a pipe (docs/HOW-IT-WORKS.md, "Images").

stdin:  u32 length, the image file's bytes (PNG, JPEG, WebP, GIF, BMP); length 0 or the pipe's end: exit
stdout: u32 length of a JSON line, the JSON {"ok", "h", "w", "ms"} or {"ok": false, "error"}, then h * w rows of 6,144 bf16
Preprocessing, the 2D positions and the layers follow transformers' glm5_next (PIL backend) and vLLM's glm_loop, without a SwiGLU limit.

  encoder.py WEIGHTS                      serve; WEIGHTS from `encoder.py --extract CHECKPOINT_DIR WEIGHTS`
"""
import io, json, math, os, struct, sys, time

PATCH, MERGE, FACTOR, HEADS, DEPTH, DIM, OUT = 14, 2, 28, 16, 24, 1024, 6144
# the model's own limit is 8,000 tokens; larger pictures are scaled down here, for the memory beside the engine
MIN_TOKENS, MAX_TOKENS = 16, int(os.environ.get("MAX_IMAGE_TOKENS", 4096))
MEAN, STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


def up(v, f=FACTOR):
    return math.ceil(v / f) * f


def canvas(h, w, max_tokens=MAX_TOKENS):
    """The aligned size: at least MIN_TOKENS and at most max_tokens squares of 28 pixels."""
    H, W = up(h), up(w)
    if H * W < MIN_TOKENS * FACTOR**2:
        s = math.sqrt(MIN_TOKENS * FACTOR**2 / (h * w))
        H, W = up(max(1, math.ceil(h * s))), up(max(1, math.ceil(w * s)))
    if H * W > max_tokens * FACTOR**2:
        lo, hi, H, W = 1, h, FACTOR, FACTOR
        while lo <= hi:
            ch = (lo + hi) // 2
            a, b = up(ch), up(max(1, w * ch // h))
            if a * b <= max_tokens * FACTOR**2:
                H, W, lo = a, b, ch + 1
            else:
                hi = ch - 1
    return H, W


def patches(data, max_tokens=MAX_TOKENS):
    """The file's bytes -> f32 [H/14 * W/14, 3 * 2 * 14 * 14] in 2 x 2 blocks, and the grid."""
    import numpy as np
    from PIL import Image, ImageOps
    Image.MAX_IMAGE_PIXELS = 60_000_000
    im = Image.open(io.BytesIO(data))
    if im.width * im.height > Image.MAX_IMAGE_PIXELS:
        raise ValueError("the image has more than 60 million pixels")
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:  # transparent parts on white
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        bg.alpha_composite(im)
        im = bg
    im = im.convert("RGB")
    w, h = im.size
    if max(h, w) > 200 * min(h, w):
        raise ValueError("the image is too long and thin")
    H, W = canvas(h, w, max_tokens)
    s = min(H / h, W / w)
    if h * w >= MIN_TOKENS * FACTOR**2:
        s = min(1.0, s)
    ch, cw = max(1, min(H, math.floor(h * s))), max(1, min(W, math.floor(w * s)))
    if (ch, cw) != (h, w):
        im = im.resize((cw, ch), Image.BICUBIC)
    a = np.zeros((H, W, 3), np.float32)
    a[:ch, :cw] = np.asarray(im)
    a = (a / 255 - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
    gh, gw = H // PATCH, W // PATCH
    a = a.transpose(2, 0, 1).reshape(3, gh // 2, 2, PATCH, gw // 2, 2, PATCH).transpose(1, 4, 2, 5, 0, 3, 6)
    a = np.broadcast_to(a[:, :, :, :, :, None], (*a.shape[:5], 2, PATCH, PATCH))
    return a.reshape(gh * gw, -1).copy(), gh, gw


class Encoder:
    def __init__(self, path, device="cuda", dtype=None):
        import torch
        from safetensors import safe_open
        # the weights stay bf16, the arithmetic is f32: in bf16 the rows of a detailed picture come out about 18 % off
        self.t, self.dev, self.dt = torch, device, dtype or torch.float32
        with safe_open(path, "pt", device=device) as f:
            self.w = {k: f.get_tensor(k) for k in f.keys()}
        self.inv = 1.0 / (10000.0 ** (torch.arange(0, 32, 2, device=device, dtype=torch.float32) / 32))

    def norm(self, x, name, eps=1e-5):
        y = x.float()
        y = y * self.t.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
        return (self.w[name].float() * y).to(self.dt)

    def lin(self, x, name):
        b = self.w.get(name + ".bias")
        return self.t.nn.functional.linear(x, self.w[name + ".weight"].to(self.dt), None if b is None else b.to(self.dt))

    def rows(self, px, gh, gw):
        t, F, W = self.t, self.t.nn.functional, self.w
        with t.inference_mode():
            x = t.from_numpy(px).to(self.dev, self.dt)
            c = lambda name: W[name].to(self.dt)
            x = F.linear(x, c("patch_embed.proj.weight").reshape(DIM, -1), c("patch_embed.proj.bias"))
            order = lambda g: g.reshape(gh // 2, 2, gw // 2, 2).permute(0, 2, 1, 3).flatten()
            H = order(t.arange(gh, device=self.dev)[:, None].expand(gh, gw))
            V = order(t.arange(gw, device=self.dev)[None].expand(gh, gw))
            f = t.cat([H[:, None].float() * self.inv, V[:, None].float() * self.inv], -1)  # [n][32]: h's 16 lanes, w's 16
            cos, sin = f.cos()[:, None], f.sin()[:, None]

            def rope(q):
                q = q.float()
                a, b = q[..., :32], q[..., 32:]
                return t.cat([a * cos - b * sin, b * cos + a * sin], -1).to(self.dt)

            n = x.shape[0]
            for i in range(DEPTH):
                p = f"blocks.{i}."
                q, k, v = self.lin(self.norm(x, p + "norm1.weight"), p + "attn.qkv").view(n, 3, HEADS, 64).unbind(1)
                q, k = rope(self.norm(q, p + "attn.q_norm.weight")), rope(self.norm(k, p + "attn.k_norm.weight"))
                a = F.scaled_dot_product_attention(*(z.transpose(0, 1)[None].contiguous() for z in (q, k, v)))
                x = x + self.lin(a[0].transpose(0, 1).reshape(n, DIM), p + "attn.proj")
                y = self.norm(x, p + "norm2.weight")
                x = x + t.cat([self.lin(F.silu(self.lin(z, p + "mlp.gate_proj")) * self.lin(z, p + "mlp.up_proj"), p + "mlp.down_proj")
                               for z in y.split(4096)])
            x = self.norm(x, "post_layernorm.weight").view(-1, 2, 2, DIM).permute(0, 3, 1, 2)
            x = F.linear(x.reshape(-1, DIM * 4), c("downsample.weight").reshape(OUT, -1), c("downsample.bias"))
            x = F.layer_norm(self.lin(x, "merger.proj"), (OUT,), c("merger.post_projection_norm.weight"), c("merger.post_projection_norm.bias"))
            x = F.gelu(x)
            return self.lin(F.silu(self.lin(x, "merger.gate_proj")) * self.lin(x, "merger.up_proj"), "merger.down_proj").to(t.bfloat16)


def extract(src, dst):
    from safetensors import safe_open
    from safetensors.torch import save_file
    wm = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
    pre, out = "model.visual.", {}
    for f in sorted({v for k, v in wm.items() if k.startswith(pre)}):
        with safe_open(os.path.join(src, f), "pt") as s:
            out.update({k[len(pre):]: s.get_tensor(k).contiguous() for k in s.keys() if k.startswith(pre)})
    save_file(out, dst)
    print(len(out), "tensors")


def serve(path):
    import torch
    rd, wr = sys.stdin.buffer, os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # nothing else may write into the pipe
    enc = Encoder(path)

    def reply(j, rows=b""):
        b = json.dumps(j).encode()
        wr.write(struct.pack("<I", len(b)) + b + rows)
        wr.flush()

    reply({"ok": True, "ready": True})
    while True:
        h = rd.read(4)
        n = struct.unpack("<I", h)[0] if len(h) == 4 else 0
        if n == 0:
            return
        data = rd.read(n)
        t0 = time.time()
        try:
            px, gh, gw = patches(data)
            r = enc.rows(px, gh, gw)
            if not torch.isfinite(r).all():
                raise ValueError("the encoder gave values that are not finite")
            r = r.view(torch.uint8).cpu().numpy().tobytes()
            reply({"ok": True, "h": gh // 2, "w": gw // 2, "ms": round(1e3 * (time.time() - t0))}, r)
        except Exception as e:  # a bad image is its request's error, not the encoder's end
            reply({"ok": False, "error": f"{type(e).__name__}: {e}"[:300]})
        torch.cuda.empty_cache()


if __name__ == "__main__":
    if sys.argv[1] == "--extract":
        extract(*sys.argv[2:4])
    else:
        serve(sys.argv[1])
