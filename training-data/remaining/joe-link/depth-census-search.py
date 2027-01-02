import os, struct, subprocess, sys
from collections import Counter, defaultdict

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

def log(*a):
    print(*a, flush=True)

MODEL = (r"~\.lmstudio\models\unsloth"
         r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
         r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
LEM_GGUF = r"D:\YourProject\moe-arm2\lemonade-b1391\build\llama-gguf.exe"

# ---------------- GGUF census (pure-python header parse) ----------------
TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18),
         3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24),
         8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
         10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110),
         12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
         14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
         16: ("I8", 1, 1), 17: ("I16", 1, 2), 18: ("I32", 1, 4),
         19: ("I64", 1, 8), 20: ("F64", 1, 8), 22: ("BF16", 1, 2)}

class Reader:
    def __init__(self, f):
        self.f = f
        self.buf = b""
        self.pos = 0  # absolute offset of buf[0]
        self.off = 0  # index into buf
    def need(self, n):
        while len(self.buf) - self.off < n:
            chunk = self.f.read(1 << 22)
            if not chunk:
                raise EOFError("unexpected EOF")
            self.buf = self.buf[self.off:] + chunk
            self.pos += self.off
            self.off = 0
    def read(self, n):
        self.need(n)
        b = self.buf[self.off:self.off + n]
        self.off += n
        return b
    def u32(self):
        return struct.unpack("<I", self.read(4))[0]
    def u64(self):
        return struct.unpack("<Q", self.read(8))[0]
    def tell(self):
        return self.pos + self.off
    def string(self):
        n = self.u64()
        return self.read(n).decode("utf-8", "replace")

def skip_value(r, vtype):
    fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
             10: 8, 11: 8, 12: 8}
    if vtype == 8:  # string
        n = r.u64(); r.read(n)
    elif vtype == 9:  # array
        et = r.u32(); n = r.u64()
        if et == 8:
            for _ in range(n):
                ln = r.u64(); r.read(ln)
        else:
            r.read(fixed[et] * n)
    else:
        r.read(fixed[vtype])

def classify(name):
    if name == "token_embd.weight":
        return "embedding"
    if name == "output.weight":
        return "lm_head"
    if name == "output_norm.weight":
        return "final_norm"
    if any(s in name for s in ("ffn_gate_exps", "ffn_up_exps",
                               "ffn_down_exps")):
        return "experts"
    if "ffn_gate_inp" in name:
        return "router"
    if "shexp" in name:
        return "shared_expert"
    if ".attn_" in name and "_norm" in name:
        return "attn_norms"
    if ".attn_" in name:
        return "attention"
    if ".ffn_norm." in name:
        return "ffn_norm"
    return "other"

log("=== GGUF CENSUS ===")
fsize = os.path.getsize(MODEL)
alignment = 32
tensors = []
with open(MODEL, "rb") as f:
    r = Reader(f)
    magic = r.read(4)
    log("magic:", magic)
    version = r.u32()
    n_tensors = r.u64()
    n_kv = r.u64()
    log("version:", version, "tensor_count:", n_tensors, "kv_count:", n_kv)
    for _ in range(n_kv):
        key = r.string()
        vt = r.u32()
        if key == "general.alignment":
            alignment = r.u32()
            log("general.alignment:", alignment)
        else:
            skip_value(r, vt)
    for _ in range(n_tensors):
        name = r.string()
        nd = r.u32()
        dims = [r.u64() for _ in range(nd)]
        ttype = r.u32()
        offset = r.u64()
        tensors.append((name, dims, ttype, offset))
    header_end = r.tell()
data_start = (header_end + alignment - 1) // alignment * alignment
log("header_end:", header_end, "data_start:", data_start,
    "file_size:", fsize)

by_type = {}
class_type = defaultdict(Counter)
unknown = Counter()
max_end = 0
for name, dims, ttype, offset in tensors:
    ne = 1
    for d in dims:
        ne *= d
    tname, be, bb = TYPES.get(ttype, (f"TYPE{ttype}", None, None))
    if be is None:
        unknown[ttype] += 1
        nbytes = 0
    else:
        nbytes = ne // be * bb
    max_end = max(max_end, offset + nbytes)
    e = by_type.setdefault(tname, {"count": 0, "elems": 0, "bytes": 0})
    e["count"] += 1; e["elems"] += ne; e["bytes"] += nbytes
    class_type[classify(name)][tname] += 1

log("parsed tensors:", len(tensors), "unknown types:", dict(unknown))
log("max(offset+size):", max_end, " file data region:", fsize - data_start,
    " diff:", (fsize - data_start) - max_end)
log("--- by type ---")
for tname, e in sorted(by_type.items(), key=lambda kv: -kv[1]["bytes"]):
    log(f"TYPE {tname}: count={e['count']} elems={e['elems']} "
        f"bytes={e['bytes']} GiB={e['bytes']/2**30:.3f}")
log("--- by class x type ---")
for cls in sorted(class_type):
    log(f"CLASS {cls}: {dict(class_type[cls])}")
for want in ("Q6_K", "Q2_K"):
    names = [n for n, d, t, o in tensors
             if TYPES.get(t, (f"TYPE{t}",))[0] == want]
    log(f"--- {want} tensors: {len(names)} ---")
    byclass = Counter(classify(n) for n in names)
    log(f"{want} by class: {dict(byclass)}")
    for n in names[:40]:
        log(f"  {want}: {n}")
    if len(names) > 40:
        log(f"  ... and {len(names) - 40} more")

log("=== llama-gguf cross-check (lemonade build) ===")
try:
    r = subprocess.run([LEM_GGUF, MODEL, "r"], capture_output=True,
                       text=True, timeout=600)
    lines = (r.stdout + r.stderr).splitlines()
    log("llama-gguf rc:", r.returncode, "lines:", len(lines))
    for ln in lines[:6]:
        log(" GGUF:", ln[:200])
    for ln in lines[-6:]:
        log(" GGUF:", ln[:200])
    import re
    cnt = Counter()
    for ln in lines:
        m = re.search(r"\b(Q2_K|Q3_K|Q4_K|Q5_K|Q6_K|Q8_0|F32|F16|Q8_K)\b", ln)
        if m:
            cnt[m.group(1)] += 1
    log("llama-gguf type mentions:", dict(cnt))
except Exception as e:
    log("llama-gguf failed:", e)

# ---------------- hipblaslt-bench scoped search ----------------
log("=== HIPBLASLT-BENCH SEARCH ===")
ROOTS = [r"D:\YourProject",
         r"D:\YourProject\moe-arm2\lemonade-b1391",
         r"~\.lmstudio\extensions\backends",
         r"C:\Program Files\AMD",
         r"D:\YourProject\gpu-driver-research\windows\venv-rocm10"]
for root in ROOTS:
    log("ROOT:", root, "exists:", os.path.isdir(root))
    if not os.path.isdir(root):
        continue
    for filt in ("hipblaslt-bench*", "hipblaslt_bench*"):
        cmd = (f"Get-ChildItem -LiteralPath '{root}' -Recurse "
               f"-Filter '{filt}' -File -ErrorAction SilentlyContinue "
               f"| ForEach-Object {{ $_.FullName }}")
        try:
            rr = subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                                capture_output=True, text=True, timeout=1200)
            hits = [x for x in rr.stdout.splitlines() if x.strip()]
            log(f" filter {filt}: {len(hits)} hits")
            for h in hits:
                log("  HIT:", h)
        except subprocess.TimeoutExpired:
            log(f" filter {filt}: TIMEOUT after 1200s")
log("CENSUS+SEARCH DONE")
