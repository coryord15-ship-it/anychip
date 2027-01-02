#!/usr/bin/env python3
"""Discovery 9070XT - job 2c: fix-ups.
1) Identify shard 2's single tensor. 2) Q6_K tensor names from the
header parser. 3) Re-run Q5_K + Q6_K cross-checks with the fixed
dequantizers. 4) Extract the Q6_K sample."""
import json, os, struct, subprocess, sys, time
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
sys.path.insert(0, "~/src/llama.cpp/gguf-py")
import gguf
from gguf.quants import dequantize as gq_dequantize

r2 = gguf.GGUFReader(S2)
for t in r2.tensors:
    hb(f"SHARD2 tensor: name={t.name!r} type={t.tensor_type} shape={t.shape} "
       f"n_elements={t.n_elements} n_bytes={t.n_bytes}")

r1 = gguf.GGUFReader(S1)
tmap = {t.name: t for t in r1.tensors}
def gguf_dequant(name):
    t = tmap[name]
    return np.asarray(gq_dequantize(t.data, t.tensor_type), dtype=np.float64)

# header parser (same as job02b) for type codes + offsets
GGML_TYPES = {0:"F32",1:"F16",6:"Q5_0",7:"Q5_1",8:"Q8_0",12:"Q4_K",13:"Q5_K",14:"Q6_K",30:"BF16"}
KV_FIXED = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def parse_header(path):
    with open(path, "rb") as f:
        data = f.read(1 << 26)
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
    return tensors, (off + align - 1) // align * align

tensors, dstart = parse_header(S1)
q6 = [n for n, (ty, d, o) in tensors.items() if ty == "Q6_K"]
hb("Q6_K tensors (header): " + ", ".join(f"{n}{tensors[n][1]}" for n in q6))

def fp16arr(b):
    return np.frombuffer(b, dtype=np.float16).astype(np.float64)

def _scales_k4(sc_bytes):
    s = np.frombuffer(sc_bytes, dtype=np.uint8).reshape(-1, 12).astype(np.int64)
    sc = np.zeros((len(s), 8)); mn = np.zeros((len(s), 8))
    for j in range(4):
        sc[:, j] = s[:, j] & 63; mn[:, j] = s[:, j + 4] & 63
    for j in range(4, 8):
        sc[:, j] = (s[:, j + 4] & 0xF) | ((s[:, j - 4] >> 6) << 4)
        mn[:, j] = (s[:, j + 4] >> 4) | ((s[:, j] >> 6) << 4)
    return sc, mn

def dq_q5_K(raw, n):
    nb = n // 256
    a = np.frombuffer(raw, dtype=np.uint8, count=nb * 176).reshape(nb, 176)
    d = fp16arr(a[:, 0:2].tobytes()).reshape(nb, 1)
    dm = fp16arr(a[:, 2:4].tobytes()).reshape(nb, 1)
    sc, mn = _scales_k4(a[:, 4:16].tobytes())
    qh = a[:, 16:48].astype(np.int64)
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
    d = fp16arr(a[:, 208:210].tobytes()).reshape(nb, 1)
    out = np.empty((nb, 2, 128))
    for h in range(2):
        q1 = ((ql[:, h, :32] % 16) | (((qh[:, h] >> 0) & 3) << 4)) - 32
        q2 = ((ql[:, h, 32:] % 16) | (((qh[:, h] >> 2) & 3) << 4)) - 32
        q3 = ((ql[:, h, :32] // 16) | (((qh[:, h] >> 4) & 3) << 4)) - 32
        q4 = ((ql[:, h, 32:] // 16) | (((qh[:, h] >> 6) & 3) << 4)) - 32
        s = sc[:, h]
        out[:, h, 0:32]   = d * np.repeat(s[:, 0:2], 16, axis=1) * q1
        out[:, h, 32:64]  = d * np.repeat(s[:, 2:4], 16, axis=1) * q2
        out[:, h, 64:96]  = d * np.repeat(s[:, 4:6], 16, axis=1) * q3
        out[:, h, 96:128] = d * np.repeat(s[:, 6:8], 16, axis=1) * q4
    return out.reshape(-1)

BLK = {"Q5_K": (176, 256), "Q6_K": (210, 256)}
DQ = {"Q5_K": dq_q5_K, "Q6_K": dq_q6_K}
def my_range(name, e0, e1):
    tname, dims, off = tensors[name]
    bs, els = BLK[tname]
    with open(S1, "rb") as f:
        f.seek(dstart + off + e0 * bs // els)
        raw = f.read((e1 - e0) * bs // els)
    return DQ[tname](raw, e1 - e0)

def rel_diff(a, b):
    d = np.sqrt(np.mean((a - b) ** 2)); r = np.sqrt(np.mean(b ** 2))
    return d / r if r else d

try:
    ref = gguf_dequant("blk.40.attn_v.weight").reshape(-1)[:1048576]
    mine = my_range("blk.40.attn_v.weight", 0, 1048576)
    hb(f"XCHECK blk.40.attn_v (Q5_K, fixed): rel_rms_diff = {rel_diff(mine, ref):.3e}")
except Exception as e:
    hb(f"XCHECK Q5_K FAILED: {type(e).__name__}: {e}")

if q6:
    nm = q6[0]
    try:
        ne = int(np.prod(tmap[nm].shape))
        cnt = min(ne, 1048576)
        ref = gguf_dequant(nm).reshape(-1)[:cnt]
        mine = my_range(nm, 0, cnt)
        hb(f"XCHECK {nm} (Q6_K): rel_rms_diff = {rel_diff(mine, ref):.3e}")
        full = gguf_dequant(nm).reshape(-1)
        idx = np.linspace(0, len(full) - 1, 131072).astype(np.int64)
        s = full[idx]
        key = "q6k_" + nm.replace(".", "_")
        np.save(f"{OUT}/samples/{key}.npy", s)
        hb(f"sample {key}: rms={np.sqrt(np.mean(s**2)):.6f} absmax={np.max(np.abs(s)):.4f}")
        man = json.load(open(f"{OUT}/manifest.json"))
        man["tensors"][key] = {"tensor": nm, "desc": "Q6_K tensor", "sample_count": int(len(s)),
            "sample_rms": float(np.sqrt(np.mean(s ** 2))),
            "sample_absmax": float(np.max(np.abs(s))), "sample_mean": float(np.mean(s))}
        json.dump(man, open(f"{OUT}/manifest.json", "w"), indent=1)
        hb("manifest updated with Q6_K sample")
    except Exception as e:
        hb(f"Q6_K sample FAILED: {type(e).__name__}: {e}")
hb("JOB2C DONE")
