"""The .glw weight file of one Spark: constants, header and table of contents, mirrored field by field from glw.h.
Used by glm54.py (writes the four files) and verify54.py (compares them with the checkpoint).

Change a struct, an enum or a layout here only together with glw.h, and raise VERSION in both: the engine refuses a
file of another version. The bytes inside a tensor are described where they are read: engine/attn/attn.h (projections)
and engine/experts/layout.h (experts)."""
import ctypes, hashlib, os, struct, subprocess, sys, tempfile

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
ATTN_TOOLS = os.path.normpath(os.path.join(ROOT, "..", "attn", "tools"))
if ATTN_TOOLS not in sys.path:
    sys.path.insert(0, ATTN_TOOLS)

MAGIC = b"GLM54W01"
VERSION = 1
ALIGN = 4096
GLOBAL = 0xFFFFFFFF
TP, D, VOCAB = 4, 6144, 154880
N_LAYERS, MTP = 78, 78
DENSE_INTER, SHARED_INTER, N_EXPERTS, EXPERT_INTER = 12288, 2048, 256, 2048
HEADS, NOPE, VD, KVL = 16, 192, 256, 512  # heads a rank, W_UK rows, W_UV rows, latent

# glw.h enums
F32, BF16, F8, U8, U32 = 1, 2, 3, 4, 5
DTYPE_NAME = {F32: "F32", BF16: "BF16", F8: "F8_E4M3", U8: "U8", U32: "U32"}
DTYPE_BYTES = {F32: 4, BF16: 2, F8: 1, U8: 1, U32: 4}
NP_DTYPE = {F32: np.float32, BF16: np.uint16, F8: np.uint8, U8: np.uint8, U32: np.uint32}
REPLICATED, ROWS, COLS, RECUT, GENERATED, RESERVED = 1, 2, 3, 4, 5, 6
KIND_NAME = {1: "replicated", 2: "rows", 3: "cols", 4: "recut", 5: "generated", 6: "reserved"}
NATURAL, T64, T128, EXPERT_POOL, INT4_TILE, BF16_TILE, NVFP4_TILE = 0, 1, 2, 3, 4, 5, 6
LAYOUT_NAME = {0: "natural", 1: "T64", 2: "T128", 3: "expert-pool", 4: "int4-tile", 5: "bf16-tile", 6: "nvfp4-tile"}
FMT_NVFP4, FMT_S3, FMT_INT4, FMT_BF16, FMT_NONE = 0, 1, 2, 3, 0xFFFFFFFF
FMT_NAME = {0: "nvfp4", 1: "s3", 2: "int4", 3: "bf16"}
LOSSY, RESERVED_FLAG, SCALE, INTERLEAVED, DEQUANT = 1, 2, 4, 8, 16

# Header: magic, version, header_bytes, rank, world, n_tensors, toc_entry_bytes, toc_offset, data_offset,
# data_bytes, file_bytes, alignment, toc_crc32c, model[64], source[256], created[32], tool[64]
HDR = struct.Struct("<8sIIIIII QQQQ II 64s256s32s64s")
# TocEntry: name[96], source[192], slice[96], dtype, ndim, shape[4], offset, bytes, kind, layout, crc32c, layer,
# blk_rows, blk_k, fmt, flags, rel_err, pad0, reserve_bytes, s2[2]
ENT = struct.Struct("<96s192s96s II 4Q QQ IIII IIII f I Q 2f")
HDR_BYTES, ENT_BYTES = 4096, 512
assert HDR.size <= HDR_BYTES and ENT.size == ENT_BYTES - 16, (HDR.size, ENT.size)
MATDESC_BYTES = 64


def align_up(x, a=ALIGN):
    return (x + a - 1) // a * a


# ---- CRC32C (crc32c.c through ctypes; built on first use when CMake has not built it) ---------------------------
_crc = None


def _crc_lib():
    global _crc
    if _crc is None:
        cands = [os.environ.get("GLW_CRC_LIB", ""),
                 os.path.join(ROOT, "..", "build", "weights", "libglw_crc.so")]
        lib = next((c for c in cands if c and os.path.exists(c)), None)
        if lib is None:
            d = os.path.join(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "glw")
            os.makedirs(d, exist_ok=True)
            src = os.path.join(ROOT, "crc32c.c")
            tag = hashlib.sha256(open(src, "rb").read()).hexdigest()[:12]
            lib = os.path.join(d, f"libglw_crc-{tag}.so")
            if not os.path.exists(lib):
                tmp = tempfile.mktemp(dir=d, suffix=".so")
                subprocess.check_call(["cc", "-O2", "-shared", "-fPIC", "-o", tmp, src])
                os.rename(tmp, lib)
        _crc = ctypes.CDLL(lib)
        _crc.glw_crc32c.restype = ctypes.c_uint32
        _crc.glw_crc32c.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
    return _crc


def crc32c(buf, crc=0):
    mv = memoryview(buf).cast("B")
    if not mv.nbytes:
        return crc
    arr = np.frombuffer(mv, np.uint8)
    return _crc_lib().glw_crc32c(arr.ctypes.data, arr.nbytes, crc)


def _check_crc():
    assert crc32c(b"123456789") == 0xE3069283, "CRC32C self-test failed"


# ---- the pluggable INT4 / BF16 tile packers -----------------------------------------------------------------------


# kBF16T (attn.h WFmt::kBF16T, attn/tools/pack.py bf16_tiles): a BF16 [N][K] projection in the GEMV's lane order,
# [N/8][K/64][2 halves][32 lanes][8 values]; the same values and bytes as row-major, read faster (docs/upstream/attention.md § 4).
# Every BF16 projection a GEMV reads is written so (layout BF16_TILE, the natural shape in the TOC) unless
# BF16_TILED[0] is False; the embedding (a row lookup), norms, router, bias and RoPE table stay natural.


# ---- the plan ---------------------------------------------------------------------------------------------------


class Out:
    def __init__(self, name, dtype, shape, layer=GLOBAL, layout=NATURAL, kind=REPLICATED, flags=0, blk=(0, 0),
                 sources=(), slice_="", fmt=FMT_NONE, reserve_bytes=0):
        self.name, self.dtype, self.shape, self.layer, self.layout = name, dtype, tuple(shape), layer, layout
        self.kind, self.flags, self.blk, self.sources, self.slice, self.fmt = kind, flags, blk, list(sources), slice_, fmt
        self.reserve_bytes = reserve_bytes
        self.bytes = 0 if kind == RESERVED else int(np.prod(self.shape)) * DTYPE_BYTES[dtype]
        self.offset = 0
        self.rel_err = 0.0
        self.s2 = (0.0, 0.0)
        self.component = ""

    def entry(self, crc):
        enc = lambda s, n: s.encode()[:n]  # noqa: E731
        if len(self.name) > 95 or len(",".join(self.sources)) > 191 or len(self.slice) > 95:
            raise SystemExit(f"{self.name}: a TOC string is too long")
        shape = list(self.shape) + [0] * (4 - len(self.shape))
        return ENT.pack(enc(self.name, 96), enc(",".join(self.sources), 192), enc(self.slice, 96), self.dtype,
                        len(self.shape), *shape, self.offset, self.bytes, self.kind, self.layout, crc, self.layer,
                        self.blk[0], self.blk[1], self.fmt, self.flags, self.rel_err, 0, self.reserve_bytes, *self.s2) + bytes(16)


def interleave(g, u):
    out = np.empty((2 * g.shape[0], g.shape[1]), g.dtype)
    out[0::2], out[1::2] = g, u
    return out


def layout_rank(units, r):
    """The rank's outputs in file order with offsets; returns (outs, toc_offset, data_offset, file_bytes)."""
    outs = [o for u in units for o in u.outs(r)]
    names = set()
    for o in outs:
        if o.name in names:
            raise SystemExit(f"plan lists {o.name} twice")
        names.add(o.name)
    toc_offset = HDR_BYTES
    data_offset = align_up(toc_offset + len(outs) * ENT_BYTES)
    off = data_offset
    for o in outs:
        if o.kind == RESERVED:
            o.offset = 0
            continue
        o.offset = off
        off += align_up(o.bytes)
    return outs, toc_offset, data_offset, off


# ---- reading a file ---------------------------------------------------------------------------------------------
def cstr(b):
    return b.split(b"\0", 1)[0].decode()


def read_toc(path):
    with open(path, "rb") as f:
        h = HDR.unpack(f.read(HDR_BYTES)[:HDR.size])
        hd = dict(zip(["magic", "version", "header_bytes", "rank", "world", "n", "entry_bytes", "toc_offset",
                       "data_offset", "data_bytes", "file_bytes", "alignment", "toc_crc"], h[:13]))
        hd.update(model=cstr(h[13]), source=cstr(h[14]), created=cstr(h[15]), tool=cstr(h[16]))
        if hd["magic"] != MAGIC:
            raise SystemExit(f"{path}: not a GLM-5.4 .glw file (magic {hd['magic']!r})")
        f.seek(hd["toc_offset"])
        raw = f.read(hd["n"] * ENT_BYTES)
    ents = []
    for i in range(hd["n"]):
        e = ENT.unpack(raw[i * ENT_BYTES:i * ENT_BYTES + ENT.size])
        ents.append(dict(name=cstr(e[0]), source=cstr(e[1]), slice=cstr(e[2]), dtype=e[3], ndim=e[4],
                         shape=tuple(e[5:5 + e[4]]), offset=e[9], bytes=e[10], kind=e[11], layout=e[12], crc=e[13],
                         layer=e[14], blk=(e[15], e[16]), fmt=e[17], flags=e[18], rel_err=e[19],
                         reserve_bytes=e[21], s2=e[22:24]))
    return hd, ents, raw


