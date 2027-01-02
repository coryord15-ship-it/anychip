import os, struct, sys
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

def log(*a):
    print(*a, flush=True)

MODEL = (r"~\.lmstudio\models\unsloth"
         r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
         r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
         8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K",
         13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "I8", 17: "I16",
         18: "I32", 19: "I64", 20: "F64", 22: "BF16"}

class Reader:
    def __init__(self, f):
        self.f = f
        self.buf = b""
        self.pos = 0
        self.off = 0
    def need(self, n):
        while len(self.buf) - self.off < n:
            chunk = self.f.read(1 << 22)
            if not chunk:
                raise EOFError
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
    def string(self):
        n = self.u64()
        return self.read(n).decode("utf-8", "replace")

def skip_value(r, vtype):
    fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
             10: 8, 11: 8, 12: 8}
    if vtype == 8:
        n = r.u64(); r.read(n)
    elif vtype == 9:
        et = r.u32(); n = r.u64()
        if et == 8:
            for _ in range(n):
                ln = r.u64(); r.read(ln)
        else:
            r.read(fixed[et] * n)
    else:
        r.read(fixed[vtype])

tensors = []
with open(MODEL, "rb") as f:
    r = Reader(f)
    r.read(4); r.u32()
    n_tensors = r.u64(); n_kv = r.u64()
    for _ in range(n_kv):
        r.string(); skip_value(r, r.u32())
    for _ in range(n_tensors):
        name = r.string()
        nd = r.u32()
        dims = [r.u64() for _ in range(nd)]
        tt = r.u32(); r.u64()
        tensors.append((name, dims, TYPES.get(tt, f"TYPE{tt}")))

def show(title, pred):
    sel = [(n, d, t) for n, d, t in tensors if pred(n, t)]
    log(f"--- {title}: {len(sel)} ---")
    kinds = Counter()
    for n, d, t in sel:
        kind = n.split(".", 2)[-1] if n.startswith("blk.") else n
        kinds[kind] += 1
    log(" kinds:", dict(kinds))
    for n, d, t in sel:
        log(f"  {t} {n} dims={d}")

show("expert tensors that are Q4_K",
     lambda n, t: "exps" in n and t == "Q4_K")
show("attention tensors that are Q5_K",
     lambda n, t: ".attn_" in n and "_norm" not in n and t == "Q5_K")
show("expert tensors by kind x type",
     lambda n, t: False)
cnt = Counter()
for n, d, t in tensors:
    if "exps" in n:
        kind = n.split(".", 2)[-1].rsplit(".weight", 1)[0]
        cnt[(kind, t)] += 1
log("experts kind x type:", dict(cnt))
cnt2 = Counter()
for n, d, t in tensors:
    if ".attn_" in n and "_norm" not in n:
        kind = n.split(".", 2)[-1].rsplit(".weight", 1)[0]
        cnt2[(kind, t)] += 1
log("attention kind x type:", dict(cnt2))
log("DETAIL DONE")
