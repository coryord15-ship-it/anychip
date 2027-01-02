# doors_lib.py -- shared machinery for the quantizer-doors program.
# GGUF KV-preserving reader/writer, Q8_0 byte codec, TQ3 recipe encode
# (Hadamard-256 + trellis-trained shared codebook) built on tq_ref/step1b_lib.
import numpy as np, struct, os, sys

# ================= GGUF with KV capture =================
GGUF_TYPES = {0:"F32",1:"F16",2:"Q4_0",3:"Q4_1",6:"Q5_0",7:"Q5_1",8:"Q8_0",9:"Q8_1",
              10:"Q2_K",11:"Q3_K",12:"Q4_K",13:"Q5_K",14:"Q6_K",15:"Q8_K",16:"IQ2_XXS",
              17:"IQ2_XS",18:"IQ3_XXS",19:"IQ1_S",20:"IQ4_NL",21:"IQ3_S",22:"IQ2_S",
              23:"IQ4_XS",24:"I8",25:"I16",26:"I32",27:"I64",28:"F64",29:"BF16"}
TYPE_IDS = {v: k for k, v in GGUF_TYPES.items()}
# gguf metadata value types
_MVT = {0:("<B",1),1:("<b",1),2:("<H",2),3:("<h",2),4:("<I",4),5:("<i",4),
        6:("<f",4),7:("<?",1),10:("<Q",8),11:("<q",8),12:("<d",8)}

class _R:
    def __init__(self, f): self.f = f
    def rd(self, fmt):
        n = struct.calcsize(fmt); return struct.unpack(fmt, self.f.read(n))
    def u32(self): return self.rd("<I")[0]
    def u64(self): return self.rd("<Q")[0]
    def s(self):
        n = self.u64(); return self.f.read(n).decode("utf-8", "replace")
    def val(self, t):
        if t == 8:
            return self.s()
        if t == 9:
            et = self.u32(); n = self.u64()
            return (et, [self.val(et) for _ in range(n)])
        fmt, _ = _MVT[t]
        return self.rd(fmt)[0]

def gguf_read_full(path):
    """Returns (version, kvs, tensors, data_base).
    kvs: list of (name, vtype, value) in file order (arrays as (etype, list)).
    tensors: {name: (dims tuple as stored, type str, offset)} in file order (dict)."""
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        r = _R(f); version = r.u32(); nten = r.u64(); nkv = r.u64()
        kvs = []
        for _ in range(nkv):
            nm = r.s(); t = r.u32(); kvs.append((nm, t, r.val(t)))
        tensors = {}
        for _ in range(nten):
            nm = r.s(); nd = r.u32(); dims = r.rd(f"<{nd}Q"); ty = r.u32(); off = r.u64()
            tensors[nm] = (tuple(int(d) for d in dims), GGUF_TYPES.get(ty, f"T{ty}"), off)
        ds = f.tell()
    return version, kvs, tensors, (ds + 31) // 32 * 32

def _w_str(f, s):
    b = s.encode("utf-8"); f.write(struct.pack("<Q", len(b))); f.write(b)

def _w_val(f, t, v):
    if t == 8:
        _w_str(f, v); return
    if t == 9:
        et, items = v
        f.write(struct.pack("<I", et)); f.write(struct.pack("<Q", len(items)))
        for it in items: _w_val(f, et, it)
        return
    fmt, _ = _MVT[t]
    f.write(struct.pack(fmt, v))

def gguf_write_file(path, version, kvs, entries):
    """entries: list of dicts {name, dims, type_id, data: bytes OR path+offset+len}.
    Computes 32-aligned offsets, writes the whole file. Returns total size."""
    sizes = []
    for e in entries:
        sizes.append(e["len"] if "len" in e else len(e["data"]))
    offs = []; o = 0
    for s in sizes:
        offs.append(o); o += s; o = (o + 31) // 32 * 32
    with open(path, "wb") as f:
        f.write(b"GGUF"); f.write(struct.pack("<I", version))
        f.write(struct.pack("<Q", len(entries))); f.write(struct.pack("<Q", len(kvs)))
        for nm, t, v in kvs:
            _w_str(f, nm); f.write(struct.pack("<I", t)); _w_val(f, t, v)
        for e, off in zip(entries, offs):
            _w_str(f, e["name"]); f.write(struct.pack("<I", len(e["dims"])))
            for d in e["dims"]: f.write(struct.pack("<Q", int(d)))
            f.write(struct.pack("<I", e["type_id"])); f.write(struct.pack("<Q", off))
        base = (f.tell() + 31) // 32 * 32
        f.write(b"\x00" * (base - f.tell()))
        for e, off in zip(entries, offs):
            f.seek(base + off)
            if "data" in e:
                f.write(e["data"])
            else:
                with open(e["src"], "rb") as sf:
                    sf.seek(e["src_off"]); left = e["len"]
                    while left > 0:
                        chunk = sf.read(min(left, 1 << 24))
                        if not chunk: raise IOError("short read on " + e["name"])
                        f.write(chunk); left -= len(chunk)
        total = base + (offs[-1] + sizes[-1] if entries else 0)
    return total

# ================= raw tensor reads =================
def read_raw(path, base, off, nbytes):
    with open(path, "rb") as f:
        f.seek(base + off); return f.read(nbytes)

def read_f16_any(path, base, info):
    """F16 tensor of any rank -> float32 array shaped reversed(dims) (numpy order)."""
    dims, ty, off = info
    assert ty == "F16", (ty, dims)
    n = 1
    for d in dims: n *= d
    raw = read_raw(path, base, off, n * 2)
    return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(tuple(reversed(dims)))

# ================= Q8_0 bytes =================
def q8_0_bytes(W):
    """float array (any shape, numel % 32 == 0) -> Q8_0 block bytes (ggml layout)."""
    x = np.ascontiguousarray(W, dtype=np.float32).reshape(-1, 32)
    amax = np.abs(x).max(axis=1)
    d = (amax / 127.0).astype(np.float32)
    dsafe = np.where(d > 0, d, 1.0)
    q = np.clip(np.round(x / dsafe[:, None]), -127, 127).astype(np.int8)
    out = np.empty((x.shape[0], 34), np.uint8)
    out[:, 0:2] = np.frombuffer(d.astype("<f2").tobytes(), np.uint8).reshape(-1, 2)
    out[:, 2:34] = np.frombuffer(q.tobytes(), np.uint8).reshape(-1, 32)
    return out.tobytes()

def q8_0_roundtrip_rel_l2(W):
    import tq_ref as tq
    b = q8_0_bytes(W)
    dec = tq.dequant_q8_0(b, int(np.prod(W.shape))).reshape(W.shape)
    return float((((W - dec) ** 2).sum() / (W ** 2).sum()) ** 0.5)

# ================= TQ3 recipe (winning config) =================
EMBED_TABLES = {"token_embd.weight", "per_layer_token_embd.weight"}

def recipe_eligible(name, dims, ty):
    """dims as stored (ne order: dims[0]=cols). Returns True iff the tensor
    takes the TQ3 recipe in the shadow builds."""
    if ty != "F16" or name in EMBED_TABLES:
        return False
    if len(dims) == 2:
        return dims[0] % 256 == 0 and dims[1] >= 16
    if len(dims) == 3:
        return dims[0] % 256 == 0 and dims[1] >= 16
    return False

_TORCH = None
def _nearest_candidates(flat, C):
    """Per-subset argmin (bj within-subset ids, dj squared distances) --
    exactly the inputs encode_viterbi_tables consumes: it reads only the
    [..., 0] (nearest) slice of the candidate tables, so the old M=8
    top-M search's extra candidates never reached the encoder (proven by
    the refire profiler: argmin paths reproduce the M=8 path's codes).
    Torch CPU argmin when available (profiled 92s vs numpy 141s per
    25M-param tensor), else tq._subset_nearest."""
    global _TORCH
    import tq_ref as tq
    if _TORCH is None:
        try:
            import torch
            torch.set_num_threads(8)
            _TORCH = torch
        except Exception:
            _TORCH = False
    if _TORCH is False:
        return tq._subset_nearest(flat, C)
    torch = _TORCH
    Ct = torch.from_numpy(C)
    cn = torch.from_numpy((C * C).sum(1).astype(np.float32))
    N = len(flat)
    bj = np.empty((N, tq.NSUB), np.int32); dj = np.empty((N, tq.NSUB), np.float32)
    CH = 32768
    for i in range(0, N, CH):
        V = torch.from_numpy(flat[i:i + CH])
        dd = cn[None, :] - 2.0 * (V @ Ct.T) + (V * V).sum(1)[:, None]
        dd = dd.reshape(-1, tq.NSUB, tq.SUB)
        vals, inds = dd.min(dim=2)
        bj[i:i + CH] = inds.numpy(); dj[i:i + CH] = vals.numpy()
        del V, dd, vals, inds
    return bj, dj

def encode_matrix(W, C, lib):
    """W: (rows, cols) float32, cols % 256 == 0. Returns dequantized What
    (same shape) via Hadamard-256 + trellis-trained shared codebook."""
    import tq_ref as tq
    Wr = lib.rotate_tensor(W, 256)
    vecs, scales16, _ = lib.split_groups(Wr, 256)
    G = vecs.shape[0]
    flat = np.ascontiguousarray(vecs.reshape(-1, tq.D))
    bj, dj = _nearest_candidates(flat, C)
    del flat
    off = (np.arange(tq.NSUB) * tq.SUB)[None, None, :, None]
    idxT = (bj.reshape(G, 256 // tq.D, tq.NSUB, 1) + off).astype(np.int32)
    dstT = dj.reshape(G, 256 // tq.D, tq.NSUB, 1)
    del bj, dj
    codes = lib.encode_viterbi_tables(idxT, dstT)
    del idxT, dstT, vecs
    What_q = lib.dequant_from_codes(codes, C, scales16, W.shape, 256)
    del codes
    return lib.rotate_tensor(What_q, 256)
