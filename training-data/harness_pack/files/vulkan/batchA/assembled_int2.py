"""gguf.py - minimal GGUF reader + K-quant dequantizer (numpy).

Just enough to extract one real weight tensor from a GGUF file:
parses the header/metadata/tensor directory, then dequantizes F32, F16,
Q4_K or Q6_K tensor data. Dequantizers are written twice (vectorized +
scalar reference) and the caller can cross-check them.
"""
import struct

import numpy as np

GGUF_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
              8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K",
              13: "Q5_K", 14: "Q6_K", 15: "Q8_K"}
_KV_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


class _Reader:
    def __init__(self, fh):
        self.fh = fh

    def read(self, n):
        data = self.fh.read(n)
        if len(data) != n:
            raise ValueError("short read")
        return data

    def u32(self):
        return struct.unpack("<I", self.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.read(8))[0]

    def string(self):
        n = self.u64()
        return self.read(n).decode("utf-8", "replace")

    def skip_value(self, vtype):
        if vtype == 8:  # STRING
            n = self.u64()
            self.fh.seek(n, 1)
        elif vtype == 9:  # ARRAY
            etype = self.u32()
            count = self.u64()
            if etype == 8:
                for _ in range(count):
                    self.string()
            else:
                self.fh.seek(_KV_SIZE[etype] * count, 1)
        else:
            self.fh.seek(_KV_SIZE[vtype], 1)

    def read_value(self, vtype):
        if vtype == 8:
            return self.string()
        if vtype == 4:
            return self.u32()
        if vtype == 6:
            return struct.unpack("<f", self.read(4))[0]
        self.skip_value(vtype)
        return None


def read_directory(path):
    """Return (metadata, tensors, data_start). tensors: list of dicts with
    name, dims, type_id, type, offset, count."""
    with open(path, "rb") as fh:
        r = _Reader(fh)
        magic = r.read(4)
        if magic != b"GGUF":
            raise ValueError(f"not a GGUF file: {path}")
        version = r.u32()
        n_tensors = r.u64()
        n_kv = r.u64()
        meta = {}
        for _ in range(n_kv):
            key = r.string()
            vtype = r.u32()
            val = r.read_value(vtype)
            if val is not None:
                meta[key] = val
        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            n_dims = r.u32()
            dims = [r.u64() for _ in range(n_dims)]
            type_id = r.u32()
            offset = r.u64()
            count = 1
            for d in dims:
                count *= d
            tensors.append({"name": name, "dims": dims, "type_id": type_id,
                            "type": GGUF_TYPES.get(type_id, f"type{type_id}"),
                            "offset": offset, "count": count})
        pos = fh.tell()
        alignment = int(meta.get("general.alignment", 32))
        data_start = (pos + alignment - 1) // alignment * alignment
        return meta, tensors, data_start


def _get_scale_min_k4(j, q):
    if j < 4:
        return q[j] & 63, q[j + 4] & 63
    return (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), \
           (q[j + 4] >> 4) | ((q[j] >> 6) << 4)


def dequant_q4_k(data, n):
    nb = n // 256
    blocks = np.frombuffer(data[:nb * 144], dtype=np.uint8).reshape(nb, 144)
    d = blocks[:, 0:2].copy().view(np.float16).astype(np.float32).ravel()
    dmin = blocks[:, 2:4].copy().view(np.float16).astype(np.float32).ravel()
    q = blocks[:, 4:16]
    qs = blocks[:, 16:144].reshape(nb, 4, 32)
    sc = np.empty((nb, 8), np.float32)
    mn = np.empty((nb, 8), np.float32)
    for j in range(8):
        if j < 4:
            sc[:, j] = q[:, j] & 63
            mn[:, j] = q[:, j + 4] & 63
        else:
            sc[:, j] = (q[:, j + 4] & 0xF) | ((q[:, j - 4] >> 6) << 4)
            mn[:, j] = (q[:, j + 4] >> 4) | ((q[:, j] >> 6) << 4)
    dsc = d[:, None] * sc
    dm = dmin[:, None] * mn
    lo = (qs & 0xF).astype(np.float32)
    hi = (qs >> 4).astype(np.float32)
    out = np.empty((nb, 4, 64), np.float32)
    out[:, :, :32] = dsc[:, [0, 2, 4, 6], None] * lo - dm[:, [0, 2, 4, 6], None]
    out[:, :, 32:] = dsc[:, [1, 3, 5, 7], None] * hi - dm[:, [1, 3, 5, 7], None]
    return out.reshape(-1)


def dequant_q4_k_scalar(data, n):
    """Reference implementation, one block at a time."""
    out = np.empty(n, np.float32)
    for b in range(n // 256):
        blk = data[b * 144:(b + 1) * 144]
        d = float(np.frombuffer(blk[0:2], dtype=np.float16)[0])
        dmin = float(np.frombuffer(blk[2:4], dtype=np.float16)[0])
        q = blk[4:16]
        qs = blk[16:144]
        base = b * 256
        for g in range(4):
            for half in range(2):
                sc, mn = _get_scale_min_k4(2 * g + half, q)
                for l in range(32):
                    byte = qs[g * 32 + l]
                    nib = (byte & 0xF) if half == 0 else (byte >> 4)
                    out[base + g * 64 + half * 32 + l] = d * sc * nib - dmin * mn
    return out


def dequant_q6_k(data, n):
    nb = n // 256
    blocks = np.frombuffer(data[:nb * 210], dtype=np.uint8).reshape(nb, 210)
    ql = blocks[:, 0:128]
    qh = blocks[:, 128:192]
    sc = blocks[:, 192:208].copy().view(np.int8).astype(np.float32)
    d = blocks[:, 208:210].copy().view(np.float16).astype(np.float32).ravel()
    idx = (np.arange(128) // 32) * 2 + (np.arange(128) % 32) // 16
    out = np.empty((nb, 256), np.float32)
    for half in range(2):
        qlh = ql[:, half * 64:(half + 1) * 64]
        qhh = qh[:, half * 32:(half + 1) * 32]
        q1 = (qlh[:, 0:32] & 0xF) | ((qhh & 0x3) << 4)
        q2 = (qlh[:, 32:64] & 0xF) | (((qhh >> 2) & 0x3) << 4)
        q3 = (qlh[:, 0:32] >> 4) | (((qhh >> 4) & 0x3) << 4)
        q4 = (qlh[:, 32:64] >> 4) | (((qhh >> 6) & 0x3) << 4)
        vals = np.stack([q1, q2, q3, q4], axis=1).reshape(-1, 128).astype(np.float32) - 32.0
        sch = sc[:, half * 8:(half + 1) * 8][:, idx]
        out[:, half * 128:(half + 1) * 128] = d[:, None] * sch * vals
    return out.reshape(-1)


def dequant_q6_k_scalar(data, n):
    out = np.empty(n, np.float32)
    idx = (np.arange(128) // 32) * 2 + (np.arange(128) % 32) // 16
    for b in range(n // 256):
        blk = data[b * 210:(b + 1) * 210]
        ql, qh = blk[0:128], blk[128:192]
        sc = np.frombuffer(blk[192:208], dtype=np.int8).astype(np.float32)
        d = float(np.frombuffer(blk[208:210], dtype=np.float16)[0])
        base = b * 256
        for half in range(2):
            for p in range(128):
                l = p % 32
                chunk = p // 32
                ql_byte = ql[half * 64 + (chunk % 2) * 32 + l]
                qh_byte = qh[half * 32 + l]
                lo = (ql_byte & 0xF) if chunk < 2 else (ql_byte >> 4)
                hi_bits = (qh_byte >> (2 * chunk)) & 0x3
                q = (lo | (hi_bits << 4)) - 32
                out[base + half * 128 + p] = d * sc[half * 8 + idx[p]] * q
    return out


def extract_tensor(path, tensor, data_start, max_elems):
    """Read and dequantize up to max_elems elements of one tensor."""
    n = min(tensor["count"], max_elems)
    tid = tensor["type_id"]
    if tid == 0:
        nbytes, conv = n * 4, lambda b: np.frombuffer(b, dtype=np.float32).astype(np.float32)
    elif tid == 1:
        nbytes, conv = n * 2, lambda b: np.frombuffer(b, dtype=np.float16).astype(np.float32)
    elif tid == 12:
        n = (n // 256) * 256
        nbytes, conv = n // 256 * 144, lambda b: dequant_q4_k(b, n)
    elif tid == 14:
        n = (n // 256) * 256
        nbytes, conv = n // 256 * 210, lambda b: dequant_q6_k(b, n)
    else:
        raise ValueError(f"unsupported tensor type {tensor['type']}")
    with open(path, "rb") as fh:
        fh.seek(data_start + tensor["offset"])
        raw = fh.read(nbytes)
    if len(raw) != nbytes:
        raise ValueError("short tensor read")
    return conv(raw), n


def pick_tensor(tensors, min_elems):
    """First big K-quant 2D weight tensor; else biggest F16/F32."""
    for t in tensors:
        if t["type_id"] in (12, 14) and t["count"] >= min_elems and len(t["dims"]) >= 2:
            return t
    for t in tensors:
        if t["type_id"] in (12, 14) and t["count"] >= min_elems:
            return t
    plain = [t for t in tensors if t["type_id"] in (0, 1)]
    if plain:
        return max(plain, key=lambda t: t["count"])
    return None
# ==== AnyChip int2 percentile-scale retest (card 3) — CPU job on the PC.
# Batch 1's int2 used scale = max|w|/2 and lost to ternary (w_rel_rms
# 0.627): outliers ate the range. This retest changes ONLY the scale
# source: 99.9th and 99th percentile of |w|. Same level set {-2,-1,0,1},
# same grading (fp64 anchor, w_rel_rms + dot_rel_rms), same synthetic
# weight vector as batch 1 (seed 20261226), plus the real Qwen4 tensor
# values batch A/B graded.
import base64
import glob
import json
import math
import os
import random

import numpy as np

SEED = 20261226
N_ERR = 2048
TRIALS = 8
RESULTS = {"job": "anychip-int2-percentile-retest", "sets": []}


def progress(done, total, label):
    print(f"PROGRESS label=int2 done={done} total={total} value={label}",
          flush=True)


def result_line(kind, rec):
    print("RESULT " + json.dumps({"kind": kind, **rec},
                                 separators=(",", ":")), flush=True)


def rms(vals):
    return math.sqrt(sum(v * v for v in vals) / len(vals))


def gen_vec(n, seed):
    rng = random.Random(seed)
    return [rng.gauss(0.0, 1.0) for _ in range(n)]


def anchor_dot(a, w):
    s = 0.0
    for i in range(len(a)):
        s += a[i] * w[i]
    return s


def grade_int2(label, w, scale, scale_name):
    q = [max(-2, min(1, int(round(x / scale)))) for x in w]
    dq = [qi * scale for qi in q]
    w_rel = rms([dq[i] - w[i] for i in range(len(w))]) / rms(w)
    diffs, refs = [], []
    for t in range(TRIALS):
        a = gen_vec(N_ERR, SEED + 100 + t)
        ref = anchor_dot(a, w)
        got = 0.0
        for i in range(len(a)):
            got += q[i] * a[i]
        diffs.append(got * scale - ref)
        refs.append(ref)
    rec = {"set": label, "scale": scale_name, "scale_value": scale,
           "w_rel_rms": w_rel, "dot_rel_rms": rms(diffs) / rms(refs),
           "clip_frac": sum(1 for x in w if abs(x) > 2 * scale) / len(w),
           "zero_frac": q.count(0) / len(q)}
    result_line("int2", rec)
    return rec


def grade_set(label, w):
    abs_sorted = np.sort(np.abs(np.asarray(w, dtype=np.float64)))
    n = len(abs_sorted)

    def pct(p):
        idx = min(n - 1, int(math.ceil(p / 100.0 * n)) - 1)
        return float(abs_sorted[max(0, idx)])

    variants = [("max", float(abs_sorted[-1]) / 2.0),
                ("p99.9", pct(99.9) / 2.0),
                ("p99", pct(99.0) / 2.0)]
    out = []
    for name, scale in variants:
        out.append(grade_int2(label, w, scale, name))
    RESULTS["sets"].append({"set": label, "n": len(w), "variants": out})
    return out


def main():
    print("ANYCHIP INT2 PERCENTILE-SCALE RETEST", flush=True)
    w = gen_vec(N_ERR, SEED)
    grade_set("synthetic_gauss", w)
    progress(1, 2, "synthetic_gauss")
    rec = {"status": "not attempted"}
    try:
        paths = sorted(glob.glob(
            r"D:\models\llm\unsloth\Qwen4-35B-A3B-GGUF\*.gguf"))
        chosen = None
        for path in paths:
            _meta, tensors, ds = read_directory(path)
            t = pick_tensor(tensors, 4_300_000)
            if t is not None:
                chosen = (path, t, ds)
                break
        if chosen is None:
            rec = {"status": "no suitable tensor found",
                   "files_scanned": [os.path.basename(p) for p in paths]}
        else:
            path, t, ds = chosen
            vals, n = extract_tensor(path, t, ds, 262144)
            rec = {"status": "ok", "file": os.path.basename(path),
                   "tensor": t["name"], "extracted": int(n)}
            grade_set("real_qwen4_blk10_ffn_gate_exps",
                      [float(x) for x in vals])
    except Exception as exc:
        rec = {"status": f"failed: {type(exc).__name__}: {exc}"}
    RESULTS["real_tensor"] = rec
    result_line("real_tensor", rec)
    progress(2, 2, "real_tensor")
    try:
        agent_dir = os.path.dirname(os.path.dirname(os.getcwd()))
        rpath = os.path.join(agent_dir, "anychip-results-int2.json")
        with open(rpath, "w", encoding="utf-8") as fh:
            json.dump(RESULTS, fh)
        print("RESULTS_FILE_WRITTEN " + rpath, flush=True)
    except Exception as exc:
        print(f"RESULTS_FILE_WRITE_FAILED: {type(exc).__name__}: {exc}",
              flush=True)
    blob = json.dumps(RESULTS, separators=(",", ":")).encode()
    print("RESULTS_JSON_B64_BEGIN", flush=True)
    b64 = base64.b64encode(blob).decode()
    for i in range(0, len(b64), 1000):
        print(b64[i:i + 1000], flush=True)
    print("RESULTS_JSON_B64_END", flush=True)
    print("=== ANYCHIP-INT2-PERCENTILE-RETEST DONE (status=done) ===",
          flush=True)


main()
