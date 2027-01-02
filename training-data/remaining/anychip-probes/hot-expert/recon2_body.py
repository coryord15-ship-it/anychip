# ==== Hot-expert leg 2 recon 2: exact per-layer expert bytes via
# GGUF offset differences (both shards). No model load.
import ctypes, json, os, re, struct

try:
    _k = ctypes.windll.kernel32
    _k.SetPriorityClass(_k.GetCurrentProcess(), 0x00004000)
except Exception:
    pass

SHARDS = [
    r"D:\models\llm\unsloth\Qwen4-35B-A3B-GGUF\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
    r"D:\models\llm\unsloth\Qwen4-35B-A3B-GGUF\Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
]
EXP_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")


class Reader:
    def __init__(self, buf):
        self.buf = buf
        self.pos = 0

    def take(self, n):
        r = self.buf[self.pos:self.pos + n]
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
    if vtype in (0, 7):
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
    raise ValueError(vtype)


def shard_sizes(path):
    with open(path, "rb") as f:
        head = f.read(64 * 1024 * 1024)  # header only; infos are small
    r = Reader(head)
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
    ds = (r.pos + align - 1) // align * align
    fsize = os.path.getsize(path)
    infos.sort(key=lambda x: x[3])
    sizes = {}
    for i, (name, dims, tt, off) in enumerate(infos):
        end = infos[i + 1][3] if i + 1 < len(infos) else fsize - ds
        sizes[name] = end - off
    return sizes


per_layer = {}
for sh in SHARDS:
    for name, sz in shard_sizes(sh).items():
        m = EXP_RE.match(name)
        if m and int(m.group(1)) < 40:
            per_layer[int(m.group(1))] = per_layer.get(int(m.group(1)), 0) + sz

vals = [per_layer[k] for k in sorted(per_layer)]
out = {
    "n_layers": len(vals),
    "per_layer_bytes": {str(k): per_layer[k] for k in sorted(per_layer)},
    "min": min(vals), "max": max(vals),
    "mean": sum(vals) / len(vals),
    "total_expert_gb": sum(vals) / 1e9,
    "cache_mib_mean_x20": round(20 * (sum(vals) / len(vals)) / (1024 * 1024)),
    "stock_gpu_expert_mib_layers20_39": round(
        sum(per_layer[k] for k in range(20, 40)) / (1024 * 1024)),
    "stock_cpu_expert_mib_layers0_19": round(
        sum(per_layer[k] for k in range(0, 20)) / (1024 * 1024)),
}
print("RESULT " + json.dumps({"kind": "expert_bytes_exact", **out},
                             separators=(",", ":")), flush=True)
print("=== HOT-EXPERT-LEG2-RECON2 DONE (status=done) ===", flush=True)
