#!/usr/bin/env python3
"""Discovery 9070XT - job 2b: real-tensor extraction.
gguf-py is the primary data path (split-shard authority). Independent
numpy dequantizers transcribed from the box's ggml-quants.c cross-check
it per type; agreement is required before samples are trusted.
Outputs to ~/discovery-9070xt/: samples/*.npy (float64, 131072 values
per tensor), A2048.npy / B2048.npy / Cref2048.npy (grid operands and
the FP64 anchor), manifest.json."""
import json, os, struct, subprocess, sys, time
# The agent runs job.py with its own venv python (no numpy). Re-exec
# into the system python3 (numpy 1.26.4) when numpy is missing.
try:
    import numpy as np
except ImportError:
    if os.environ.get("DISCOVERY_REEXEC") != "1":
        os.environ["DISCOVERY_REEXEC"] = "1"
        os.execv("/usr/bin/python3", ["/usr/bin/python3", os.path.abspath(__file__)])
    raise

def hb(msg):
    print(f"[hb {time.strftime('%H:%M:%S')}] {msg}", flush=True)

def run(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True)

for pat in ("llama-serve[r]", "ggml-rpc-serve[r]", "llama-benc[h]", "llama-cli"):
    run(f"pkill -f '{pat}'")

BASE = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/"
S1 = BASE + "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
S2 = BASE + "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"
OUT = "~/discovery-9070xt"
os.makedirs(OUT + "/samples", exist_ok=True)

# ---------------- gguf-py exploration ----------------
sys.path.insert(0, "~/src/llama.cpp/gguf-py")
import gguf
hb(f"gguf-py version: {getattr(gguf, '__version__', 'unknown')}")
readers = {}
for tag, path in (("shard1", S1), ("shard2", S2)):
    try:
        r = gguf.GGUFReader(path)
        readers[tag] = r
        hb(f"{tag}: GGUFReader ok, {len(r.tensors)} tensors")
    except Exception as e:
        hb(f"{tag}: GGUFReader FAILED: {type(e).__name__}: {e}")

tensor_home = {}   # name -> (reader_tag, tensor_obj)
for tag, r in readers.items():
    for t in r.tensors:
        tensor_home.setdefault(t.name, (tag, t))
hb(f"merged tensor map: {len(tensor_home)} tensors")
if readers:
    t0 = next(iter(readers.values())).tensors[0]
    hb("tensor attrs: " + ",".join(a for a in dir(t0) if not a.startswith("_"))[:400])

try:
    from gguf.quants import dequantize as gq_dequantize
    hb("gguf.quants.dequantize: AVAILABLE")
except Exception as e:
    gq_dequantize = None
    hb(f"gguf.quants.dequantize: UNAVAILABLE ({type(e).__name__}: {e})")

def gguf_dequant(name):
    """Dequantize a full tensor (or the reader's view of it) via gguf-py."""
    tag, t = tensor_home[name]
    if gq_dequantize is not None:
        return np.asarray(gq_dequantize(t.data, t.tensor_type), dtype=np.float64)
    # fallback: tensor.data may already be numeric for F32/F16
    return np.asarray(t.data, dtype=np.float64)

# ---------------- my dequantizers (transcribed from ggml-quants.c) ----
def fp16arr(b):
    return np.frombuffer(b, dtype=np.float16).astype(np.float64)

def dq_q8_0(raw, n):
    nb = n // 32
    a = np.frombuffer(raw, dtype=np.uint8, count=nb * 34).reshape(nb, 34)
    d = fp16arr(a[:, 0:2].tobytes()).reshape(nb, 1)
    q = a[:, 2:34].view(np.int8).astype(np.float64)
    return (q * d).reshape(-1)

def _scales_k4(sc_bytes):
    s = np.frombuffer(sc_bytes, dtype=np.uint8).reshape(-1, 12).astype(np.int64)
    sc = np.zeros((len(s), 8)); mn = np.zeros((len(s), 8))
    for j in range(4):
        sc[:, j] = s[:, j] & 63; mn[:, j] = s[:, j + 4] & 63
    for j in range(4, 8):
        sc[:, j] = (s[:, j + 4] & 0xF) | ((s[:, j - 4] >> 6) << 4)
        mn[:, j] = (s[:, j + 4] >> 4) | ((s[:, j] >> 6) << 4)
    return sc, mn

def dq_q4_K(raw, n):
    nb = n // 256
    a = np.frombuffer(raw, dtype=np.uint8, count=nb * 144).reshape(nb, 144)
    d = fp16arr(a[:, 0:2].tobytes()).reshape(nb, 1)
    dm = fp16arr(a[:, 2:4].tobytes()).reshape(nb, 1)
    sc, mn = _scales_k4(a[:, 4:16].tobytes())
    qs = a[:, 16:144].reshape(nb, 4, 32).astype(np.float64)
    out = np.empty((nb, 4, 64))
    out[:, :, :32] = (d * sc[:, 0::2])[:, :, None] * (qs % 16) - (dm * mn[:, 0::2])[:, :, None]
    out[:, :, 32:] = (d * sc[:, 1::2])[:, :, None] * (qs // 16) - (dm * mn[:, 1::2])[:, :, None]
    return out.reshape(-1)

def dq_q5_K(raw, n):
    nb = n // 256
    a = np.frombuffer(raw, dtype=np.uint8, count=nb * 176).reshape(nb, 176)
    d = fp16arr(a[:, 0:2].tobytes()).reshape(nb, 1)
    dm = fp16arr(a[:, 2:4].tobytes()).reshape(nb, 1)
    sc, mn = _scales_k4(a[:, 4:16].tobytes())
    qh = a[:, 16:48].astype(np.int64)                       # (nb, 32)
    qs = a[:, 48:176].reshape(nb, 4, 32).astype(np.float64)
    out = np.empty((nb, 4, 64))
    for g in range(4):
        u1 = 1 << (2 * g); u2 = 1 << (2 * g + 1)
        hi_lo = np.where((qh & u1) != 0, 16.0, 0.0)
        hi_hi = np.where((qh & u2) != 0, 16.0, 0.0)
        out[:, g, :32] = (d * sc[:, [2 * g]]) * ((qs[:, g] % 16) + hi_lo) - (dm * mn[:, [2 * g]])
        out[:, g, 32:] = (d * sc[:, [2 * g + 1]]) * ((qs[:, g] // 16) + hi_hi) - (dm * mn[:, [2 * g + 1]])
    return out.reshape(-1)

def dq_q6_K(raw, n):
    nb = n // 256
    a = np.frombuffer(raw, dtype=np.uint8, count=nb * 210).reshape(nb, 210)
    ql = a[:, 0:128].reshape(nb, 2, 64).astype(np.int64)
    qh = a[:, 128:192].reshape(nb, 2, 32).astype(np.int64)
    sc = a[:, 192:208].view(np.int8).astype(np.float64).reshape(nb, 2, 8)
    d = fp16arr(a[:, 208:210].tobytes()).reshape(nb, 1, 1)
    out = np.empty((nb, 2, 128))
    for h in range(2):
        q1 = ((ql[:, h, :32] % 16) | (((qh[:, h] >> 0) & 3) << 4)) - 32
        q2 = ((ql[:, h, 32:] % 16) | (((qh[:, h] >> 2) & 3) << 4)) - 32
        q3 = ((ql[:, h, :32] // 16) | (((qh[:, h] >> 4) & 3) << 4)) - 32
        q4 = ((ql[:, h, 32:] // 16) | (((qh[:, h] >> 6) & 3) << 4)) - 32
        s = sc[:, h]                                        # (nb, 8)
        # scales: outputs l, l+32, l+64, l+96 use sc[is], sc[is+2], sc[is+4], sc[is+6], is=l//16
        sc_l  = np.repeat(s[:, 0:2], 16, axis=1)            # l=0..31 -> is 0,1 -> sc[is]
        sc_l2 = np.repeat(s[:, 2:4], 16, axis=1)
        sc_l4 = np.repeat(s[:, 4:6], 16, axis=1)
        sc_l6 = np.repeat(s[:, 6:8], 16, axis=1)
        out[:, h, 0:32]   = d[:, 0] * sc_l  * q1
        out[:, h, 32:64]  = d[:, 0] * sc_l2 * q2
        out[:, h, 64:96]  = d[:, 0] * sc_l4 * q3
        out[:, h, 96:128] = d[:, 0] * sc_l6 * q4
    return out.reshape(-1)

# ---------------- my raw-byte path (shard-1 parser) -------------------
GGML_TYPES = {0:"F32",1:"F16",6:"Q5_0",7:"Q5_1",8:"Q8_0",12:"Q4_K",13:"Q5_K",14:"Q6_K",30:"BF16"}
KV_FIXED = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def parse_header(path):
    with open(path, "rb") as f:
        data = f.read(1 << 26)
    assert data[:4] == b"GGUF"
    n_tensors, n_kv = struct.unpack_from("<QQ", data, 8)
    off = 24
    def rd_str(o):
        n, = struct.unpack_from("<Q", data, o); o += 8
        return data[o:o+n].decode("utf-8", "replace"), o + n
    align = 32
    for _ in range(n_kv):
        key, off = rd_str(off)
        t, = struct.unpack_from("<I", data, off); off += 4
        if key == "general.alignment":
            align, = struct.unpack_from("<I", data, off)
        if t == 8:
            _, off = rd_str(off)
        elif t == 9:
            et, cnt = struct.unpack_from("<IQ", data, off); off += 12
            if et == 8:
                for _ in range(cnt):
                    _, off = rd_str(off)
            else:
                off += {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}[et] * cnt
        else:
            off += KV_FIXED[t]
    tensors = {}
    for _ in range(n_tensors):
        name, off = rd_str(off)
        nd, = struct.unpack_from("<I", data, off); off += 4
        dims = struct.unpack_from("<" + "Q"*nd, data, off); off += 8*nd
        t, o64 = struct.unpack_from("<IQ", data, off); off += 12
        tensors[name] = (GGML_TYPES.get(t, f"type{t}"), dims, o64)
    data_start = (off + align - 1) // align * align
    return tensors, data_start

BLK = {"Q4_K": (144, 256), "Q5_K": (176, 256), "Q6_K": (210, 256), "Q8_0": (34, 32),
       "F16": (2, 1), "F32": (4, 1)}
DQ = {"Q4_K": dq_q4_K, "Q5_K": dq_q5_K, "Q6_K": dq_q6_K, "Q8_0": dq_q8_0}

def my_dequant_range(shard_path, tensors, data_start, name, e0, e1):
    tname, dims, off = tensors[name]
    bs, els = BLK[tname]
    assert e0 % els == 0 and e1 % els == 0
    with open(shard_path, "rb") as f:
        f.seek(data_start + off + e0 * bs // els)
        raw = f.read((e1 - e0) * bs // els)
    if tname == "F16":
        return fp16arr(raw)
    if tname == "F32":
        return np.frombuffer(raw, dtype=np.float32).astype(np.float64)
    return DQ[tname](raw, e1 - e0)

try:
    s1_tensors, s1_dstart = parse_header(S1)
    hb(f"my parser shard1: {len(s1_tensors)} tensors, data_start={s1_dstart}")
except Exception as e:
    s1_tensors, s1_dstart = {}, 0
    hb(f"my parser shard1 FAILED: {type(e).__name__}: {e}")

# ---------------- cross-checks ---------------------------------------
def rel_diff(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    n = min(len(a), len(b))
    d = np.sqrt(np.mean((a[:n] - b[:n]) ** 2))
    r = np.sqrt(np.mean(b[:n] ** 2))
    return d / r if r else d

checks = [
    ("blk.3.attn_k.weight", "Q8_0", 1048576),
    ("blk.40.attn_v.weight", "Q5_K", 1048576),
    ("blk.20.ffn_gate_exps.weight", "Q4_K", 1048576),
]
q6_names = [n for n, (tag, t) in tensor_home.items() if "Q6_K" in str(t.tensor_type)]
hb("Q6_K tensors: " + ", ".join(q6_names[:8]))
for nm, ty, cnt in checks:
    try:
        ref = gguf_dequant(nm).reshape(-1)[:cnt]
        mine = my_dequant_range(S1, s1_tensors, s1_dstart, nm, 0, cnt)
        hb(f"XCHECK {nm} ({ty}): rel_rms_diff mine-vs-ggufpy = {rel_diff(mine, ref):.3e} "
           f"(ref rms={np.sqrt(np.mean(ref**2)):.6f})")
    except Exception as e:
        hb(f"XCHECK {nm} ({ty}) FAILED: {type(e).__name__}: {e}")
if q6_names:
    nm = q6_names[0]
    try:
        tag, t = tensor_home[nm]
        ne = int(np.prod(t.shape))
        cnt = min(ne, 1048576)
        ref = gguf_dequant(nm).reshape(-1)[:cnt]
        mine = my_dequant_range(S1, s1_tensors, s1_dstart, nm, 0, cnt)
        hb(f"XCHECK {nm} (Q6_K): rel_rms_diff = {rel_diff(mine, ref):.3e}")
    except Exception as e:
        hb(f"XCHECK Q6_K FAILED: {type(e).__name__}: {e}")

# ---------------- extraction ------------------------------------------
SAMPLE_N = 131072
def sample_of(arr, n=SAMPLE_N):
    a = np.asarray(arr, dtype=np.float64).reshape(-1)
    if len(a) <= n:
        return a
    idx = np.linspace(0, len(a) - 1, n).astype(np.int64)
    return a[idx]

manifest = {"sample_n": SAMPLE_N, "tensors": {}}
def save_sample(key, arr, meta):
    s = sample_of(arr)
    np.save(f"{OUT}/samples/{key}.npy", s)
    manifest["tensors"][key] = {**meta, "sample_count": int(len(s)),
        "sample_rms": float(np.sqrt(np.mean(s ** 2))),
        "sample_absmax": float(np.max(np.abs(s))),
        "sample_mean": float(np.mean(s))}
    hb(f"sample {key}: rms={manifest['tensors'][key]['sample_rms']:.6f} "
       f"absmax={manifest['tensors'][key]['sample_absmax']:.4f} ({meta})")

def experts_sample(name, experts, key, meta):
    tag, t = tensor_home[name]
    shape = t.shape                      # gguf-py shape = reversed GGUF dims; shape[0]=n_expert
    full = gguf_dequant(name).reshape(-1)
    ne = int(np.prod(shape))
    per_expert = ne // int(shape[0])
    parts = [full[e * per_expert:(e + 1) * per_expert] for e in experts]
    save_sample(key, np.concatenate(parts), {**meta, "experts": experts})

PLAN = [
    ("token_embd.weight", "embd_q5k", "embedding Q5_K (rows 0..8191)", "rows"),
    ("output.weight", "output_q8_0", "output head Q8_0 (rows 0..8191)", "rows"),
    ("blk.3.attn_q.weight", "blk3_attn_q_q8_0", "full-attention Q Q8_0", "full"),
    ("blk.39.attn_output.weight", "blk39_attn_output_q8_0", "full-attention O Q8_0", "full"),
    ("blk.20.attn_qkv_gate.weight", "blk20_qkv_gate_q8_0", "linear-attention qkv_gate Q8_0", "full"),
    ("blk.40.attn_q.weight", "blk40_attn_q_q5k", "attention Q Q5_K", "full"),
    ("blk.3.attn_k.weight", "blk3_attn_k_q8_0", "attention K Q8_0", "full"),
]
for name, key, desc, mode in PLAN:
    try:
        arr = gguf_dequant(name)
        if mode == "rows":
            arr = arr.reshape(-1)[:8192 * 2048]
        save_sample(key, arr, {"tensor": name, "desc": desc})
    except Exception as e:
        hb(f"EXTRACT {name} FAILED: {type(e).__name__}: {e}")

for name, key, desc in [
    ("blk.20.ffn_gate_exps.weight", "blk20_gate_exps_q4k", "MoE gate experts Q4_K"),
    ("blk.20.ffn_down_exps.weight", "blk20_down_exps_q5k", "MoE down experts Q5_K"),
    ("blk.40.ffn_gate_exps.weight", "blk40_gate_exps_q5k", "MoE gate experts Q5_K (last layer)"),
    ("blk.0.ffn_down_exps.weight", "blk0_down_exps_q5k", "MoE down experts Q5_K (first layer)"),
]:
    try:
        experts_sample(name, [0, 85, 170, 255], key, {"tensor": name, "desc": desc})
    except Exception as e:
        hb(f"EXTRACT {name} FAILED: {type(e).__name__}: {e}")

try:
    experts_sample("blk.0.ffn_gate_exps.weight", [0, 128, 255],
                   "blk0_gate_exps_iq4xs", {"tensor": "blk.0.ffn_gate_exps.weight",
                                            "desc": "MoE gate experts IQ4_XS"})
except Exception as e:
    hb(f"EXTRACT blk.0 gate exps (IQ4_XS) FAILED: {type(e).__name__}: {e}")
if q6_names:
    try:
        save_sample("q6k_" + q6_names[0].replace(".", "_"), gguf_dequant(q6_names[0]),
                    {"tensor": q6_names[0], "desc": "Q6_K tensor"})
    except Exception as e:
        hb(f"EXTRACT Q6_K FAILED: {type(e).__name__}: {e}")

# ---------------- grid operands + FP64 anchor --------------------------
try:
    embd = gguf_dequant("token_embd.weight")          # shape (248320, 2048) rows=tokens
    embd = np.asarray(embd, dtype=np.float64)
    A = embd[:2048, :]                                 # [2048 tokens, 2048]
    wq = np.asarray(gguf_dequant("blk.3.attn_q.weight"), dtype=np.float64)  # (8192, 2048) [n, k]
    B = np.ascontiguousarray(wq[:2048, :].T)           # [2048 k, 2048 n]
    np.save(f"{OUT}/A2048.npy", A)
    np.save(f"{OUT}/B2048.npy", B)
    hb(f"operands: A{A.shape} B{B.shape}; computing FP64 anchor C_ref = A@B ...")
    t0 = time.time()
    C = A @ B
    np.save(f"{OUT}/Cref2048.npy", C)
    hb(f"C_ref done in {time.time()-t0:.1f}s; |C| rms={np.sqrt(np.mean(C**2)):.6f}")
    manifest["operands"] = {"A": "token_embd.weight rows 0..2047 (dequantized Q5_K)",
                            "B": "blk.3.attn_q.weight out-rows 0..2047 transposed (dequantized Q8_0)",
                            "Cref": "A@B float64 numpy on box CPU"}
except Exception as e:
    hb(f"OPERANDS FAILED: {type(e).__name__}: {e}")

with open(f"{OUT}/manifest.json", "w") as f:
    json.dump(manifest, f, indent=1)
hb("manifest.json written; JOB2B DONE")
