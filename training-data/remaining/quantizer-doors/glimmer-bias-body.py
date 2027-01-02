import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import os, json, struct, time
import numpy as np
try:
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
except Exception:
    pass

CONFIG = __CFG__
MASTER = r"D:\our-exl3\doors\glimmer\glimmer-master-f16.gguf"
SHADOW = r"D:\our-exl3\doors\glimmer\glimmer-shadow-q8.gguf"
t0 = time.time()

def parse_gguf(path):
    with open(path, "rb") as f:
        magic, ver, nt, nkv = struct.unpack("<IIQQ", f.read(24))
        assert magic == 0x46554747, hex(magic)
        align = 32
        kvs = {}
        def rd_str():
            (n,) = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8", "replace")
        def skip_val(t):
            if t in (0, 1, 7): f.seek(1, 1)
            elif t in (2, 3): f.seek(2, 1)
            elif t in (4, 5, 6): f.seek(4, 1)
            elif t in (10, 11, 12): f.seek(8, 1)
            elif t == 8:
                (n,) = struct.unpack("<Q", f.read(8)); f.seek(n, 1)
            elif t == 9:
                (et,) = struct.unpack("<I", f.read(4))
                (cnt,) = struct.unpack("<Q", f.read(8))
                for _ in range(cnt): skip_val(et)
            else: raise ValueError("kv type %d" % t)
        def rd_val(t):
            if t == 4: return struct.unpack("<I", f.read(4))[0]
            if t == 9:
                (et,) = struct.unpack("<I", f.read(4))
                (cnt,) = struct.unpack("<Q", f.read(8))
                vals = [rd_val(et) for _ in range(cnt)]
                return vals
            skip_val(t); return None
        for _ in range(nkv):
            k = rd_str(); (t,) = struct.unpack("<I", f.read(4))
            v = rd_val(t)
            if k == "general.alignment" and isinstance(v, int): align = v
            kvs[k] = v
        tensors = {}
        for _ in range(nt):
            name = rd_str()
            (nd,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack("<%dQ" % nd, f.read(8 * nd))
            (tt,) = struct.unpack("<I", f.read(4))
            (off,) = struct.unpack("<Q", f.read(8))
            tensors[name] = (dims, tt, off)
        data_start = (f.tell() + align - 1) // align * align
    return tensors, data_start

mt, mstart = parse_gguf(MASTER)
st, sstart = parse_gguf(SHADOW)
print("master tensors:", len(mt), "shadow tensors:", len(st), flush=True)

eligible = sorted(n for n in mt if n in st and st[n][1] == 8)
print("recipe-encoded (shadow type Q8_0):", len(eligible), flush=True)
try:
    inv = json.load(open(r"D:\our-exl3\doors\glimmer\master-inventory.json"))
    inv_names = set()
    def collect(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in ("name", "tensor") and isinstance(v, str): inv_names.add(v)
                else: collect(v)
        elif isinstance(o, list):
            for v in o: collect(v)
    collect(inv)
    extra = [n for n in eligible if inv_names and n not in inv_names]
    print("Q8_0 tensors not in inventory name set:", extra[:10], flush=True)
except Exception as e:
    print("inventory diff skipped:", e, flush=True)
print("eligible:", len(eligible), flush=True)
step = max(1, len(eligible) // 20)
sample = eligible[::step][:20]
for extra in ("output.weight",):
    if extra in eligible and extra not in sample: sample.append(extra)
print("sample:", len(sample), flush=True)

def read_f16(path, start, off, count, chunk=1 << 22):
    out = np.empty(count, dtype=np.float32)
    with open(path, "rb") as f:
        f.seek(start + off)
        done = 0
        while done < count:
            n = min(chunk, count - done)
            buf = f.read(n * 2)
            out[done:done + n] = np.frombuffer(buf, dtype="<f2").astype(np.float32)
            done += n
    return out

def read_q8(path, start, off, count, chunk_blocks=1 << 15):
    assert count % 32 == 0
    out = np.empty(count, dtype=np.float32)
    nblocks = count // 32
    with open(path, "rb") as f:
        f.seek(start + off)
        done = 0
        while done < nblocks:
            nb = min(chunk_blocks, nblocks - done)
            buf = f.read(nb * 34)
            raw = np.frombuffer(buf, dtype=np.uint8).reshape(nb, 34)
            scales = raw[:, :2].copy().view("<f2").reshape(nb).astype(np.float32)
            qs = raw[:, 2:].copy().view(np.int8).astype(np.float32)
            out[done * 32:(done + nb) * 32] = (qs * scales[:, None]).reshape(-1)
            done += nb
    return out

rows = []
for name in sample:
    dims, tt, off = mt[name]
    count = 1
    for d in dims: count *= d
    sdims, stt, soff = st[name]
    assert stt == 8, (name, stt)
    W = read_f16(MASTER, mstart, off, count)
    H = read_q8(SHADOW, sstart, soff, count)
    ww = float(np.dot(W, W)); hh = float(np.dot(H, H)); wh = float(np.dot(W, H))
    diff = W - H
    rel_before = float(np.sqrt(max(ww - 2 * wh + hh, 0.0) / ww))
    alpha = wh / hh if hh > 0 else 0.0
    rel_after = float(np.sqrt(max(1.0 - (wh * wh) / (ww * hh), 0.0)))
    impr = (rel_before - rel_after) / rel_before * 100.0 if rel_before > 0 else 0.0
    mean_err = float(diff.mean()); std_w = float(W.std())
    rows.append({"name": name, "n": count, "alpha": round(alpha, 5),
                 "norm_ratio": round(float(np.sqrt(hh / ww)), 5),
                 "rel_before": round(rel_before, 5), "rel_after_gain": round(rel_after, 5),
                 "improve_pct": round(impr, 2), "mean_err_over_std": round(mean_err / std_w, 5)})
    print("AUDIT", json.dumps(rows[-1]), flush=True)
    del W, H, diff

alphas = np.array([r["alpha"] for r in rows]); imprs = np.array([r["improve_pct"] for r in rows])
wavg_rel = float(np.sqrt(sum(r["rel_before"] ** 2 * r["n"] for r in rows) / sum(r["n"] for r in rows)))
summary = {"sampled": len(rows), "median_alpha": round(float(np.median(alphas)), 5),
           "alpha_min": round(float(alphas.min()), 5), "alpha_max": round(float(alphas.max()), 5),
           "median_improve_pct": round(float(np.median(imprs)), 2),
           "weighted_rel_before": round(wavg_rel, 5), "seconds": round(time.time() - t0)}
print("SUMMARY", json.dumps(summary), flush=True)
print("=== BIAS AUDIT DONE (status=done) ===", flush=True)
