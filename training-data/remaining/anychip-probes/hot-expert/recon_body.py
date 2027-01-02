# ==== Hot-expert leg 2 recon (no model load, no GPU work).
# Reads leg-1 imatrix GGUFs on the PC -> per-layer skew rankings
# (per class + pooled). Reads the model GGUF header -> per-layer
# expert byte size (for the MoE-cache arm budget). Verifies binaries.
import ctypes, json, os, re, struct, subprocess

try:
    _k = ctypes.windll.kernel32
    _k.SetPriorityClass(_k.GetCurrentProcess(), 0x00004000)
except Exception:
    pass

BIN_DIR = r"D:\tools\llamacpp-vulkan-current"
WORK = r"D:\tools\hot-expert-run"
MODEL = (r"D:\models\llm\unsloth\Qwen4-35B-A3B-GGUF"
         r"\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
CLASSES = ["coding", "prose", "json", "math"]


def result_line(kind, rec):
    print("RESULT " + json.dumps({"kind": kind, **rec},
                                 separators=(",", ":")), flush=True)


class Reader:
    def __init__(self, buf):
        self.buf = buf
        self.pos = 0

    def take(self, n):
        r = self.buf[self.pos:self.pos + n]
        if len(r) != n:
            raise ValueError("eof")
        self.pos += n
        return r

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]

    def i32(self):
        return struct.unpack("<i", self.take(4))[0]

    def string(self):
        n = self.u64()
        return self.take(n).decode("utf-8", "replace")


def meta_value(r, vtype):
    if vtype == 0:
        return struct.unpack("<B", r.take(1))[0]
    if vtype == 1:
        return struct.unpack("<b", r.take(1))[0]
    if vtype == 2:
        return struct.unpack("<H", r.take(2))[0]
    if vtype == 3:
        return struct.unpack("<h", r.take(2))[0]
    if vtype == 4:
        return r.u32()
    if vtype == 5:
        return r.i32()
    if vtype == 6:
        return struct.unpack("<f", r.take(4))[0]
    if vtype == 7:
        return struct.unpack("<B", r.take(1))[0] != 0
    if vtype == 8:
        return r.string()
    if vtype == 9:
        et = r.u32()
        n = r.u64()
        return [meta_value(r, et) for _ in range(n)]
    if vtype == 10:
        return r.u64()
    if vtype == 11:
        return struct.unpack("<q", r.take(8))[0]
    if vtype == 12:
        return struct.unpack("<d", r.take(8))[0]
    raise ValueError(f"meta type {vtype}")


def read_header(path):
    with open(path, "rb") as f:
        buf = f.read()
    r = Reader(buf)
    assert r.take(4) == b"GGUF"
    r.u32()
    n_tensors = r.u64()
    n_kv = r.u64()
    meta = {}
    for _ in range(n_kv):
        k = r.string()
        meta[k] = meta_value(r, r.u32())
    infos = []
    for _ in range(n_tensors):
        name = r.string()
        nd = r.u32()
        dims = [r.u64() for _ in range(nd)]
        tt = r.u32()
        off = r.u64()
        infos.append((name, dims, tt, off))
    align = int(meta.get("general.alignment", 32))
    data_start = (r.pos + align - 1) // align * align
    return buf, meta, infos, data_start


COUNTS_RE = re.compile(r"^blk\.(\d+)\.ffn_gate_exps\.weight\.counts$")


def layer_counts(path):
    buf, _m, infos, ds = read_header(path)
    out = {}
    for name, dims, tt, off in infos:
        m = COUNTS_RE.match(name)
        if m and tt == 0:
            n = 1
            for d in dims:
                n *= d
            out[int(m.group(1))] = list(
                struct.unpack(f"<{n}f", buf[ds + off: ds + off + 4 * n]))
    return out


def c025(counts):
    total = sum(counts)
    if total <= 0:
        return 0.0
    desc = sorted(counts, reverse=True)
    k = max(1, int(round(0.25 * len(desc))))
    return sum(desc[:k]) / total


def eff_exp(counts):
    import math
    total = sum(counts)
    if total <= 0:
        return 0.0
    ps = [c / total for c in counts if c > 0]
    return math.exp(-sum(p * math.log(p) for p in ps))


# ---- binaries
bins = {b: os.path.exists(os.path.join(BIN_DIR, b))
        for b in ("llama-server.exe", "llama-bench.exe",
                  "llama-imatrix.exe")}
result_line("binaries", bins)
r = subprocess.run([os.path.join(BIN_DIR, "llama-bench.exe"),
                    "--list-devices"], capture_output=True, text=True,
                   timeout=180, cwd=BIN_DIR,
                   env={**os.environ, "GGML_VK_VISIBLE_DEVICES": "0"})
result_line("devices_pin0", {"lines": [ln.strip() for ln in
                                       (r.stdout + r.stderr).splitlines()
                                       if "Vulkan" in ln]})

# ---- per-layer rankings from leg-1 counts
per_class = {}
for cls in CLASSES:
    p = os.path.join(WORK, f"imatrix-{cls}.gguf")
    if not os.path.exists(p):
        result_line("missing", {"file": p})
        continue
    per_class[cls] = layer_counts(p)
    result_line("class_layers", {"cls": cls,
                                 "n_layers": len(per_class[cls])})

pooled = {}
for cls, lc in per_class.items():
    for il, counts in lc.items():
        if il not in pooled:
            pooled[il] = [0.0] * len(counts)
        for i, v in enumerate(counts):
            pooled[il][i] += v


def ranking(lc):
    rows = [{"layer": il, "c025": round(c025(c), 4),
             "eff": round(eff_exp(c), 1)} for il, c in lc.items()]
    rows.sort(key=lambda x: -x["c025"])
    return rows


out = {"rankings": {}, "cpu_sets_top20": {}}
for cls, lc in per_class.items():
    rk = ranking(lc)
    out["rankings"][cls] = rk
    out["cpu_sets_top20"][cls] = sorted(x["layer"] for x in rk[:20])
rk_pool = ranking(pooled)
out["rankings"]["pooled"] = rk_pool
out["cpu_sets_top20"]["pooled"] = sorted(x["layer"] for x in rk_pool[:20])
out["stock_set"] = list(range(20))
for k, v in out["cpu_sets_top20"].items():
    out[f"overlap_stock_{k}"] = len(set(v) & set(range(20)))
result_line("rankings", out)

# ---- per-layer expert bytes from the model header
# ggml type -> (block elems, block bytes) for the types we may meet
TSIZE = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 34),
         7: (32, 36), 8: (32, 22), 9: (32, 24), 10: (256, 84),
         11: (256, 110), 12: (256, 144), 13: (256, 176),
         14: (256, 210), 15: (256, 292)}
_buf, _meta, infos, _ds = read_header(MODEL)
EXP_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
per_layer_bytes = {}
unknown = []
for name, dims, tt, _off in infos:
    m = EXP_RE.match(name)
    if not m:
        continue
    if tt not in TSIZE:
        unknown.append((name, tt))
        continue
    n = 1
    for d in dims:
        n *= d
    be, bb = TSIZE[tt]
    per_layer_bytes[int(m.group(1))] = \
        per_layer_bytes.get(int(m.group(1)), 0) + (n // be) * bb
vals = sorted(set(per_layer_bytes.values()))
result_line("expert_bytes", {
    "n_layers_in_shard1": len(per_layer_bytes),
    "distinct_per_layer_bytes": vals,
    "per_layer_bytes_first": vals[0] if vals else None,
    "cache_mib_for_20_layers": (round(20 * vals[0] / (1024 * 1024))
                                if vals else None),
    "unknown_types": unknown[:5]})
print("=== HOT-EXPERT-LEG2-RECON DONE (status=done) ===", flush=True)
