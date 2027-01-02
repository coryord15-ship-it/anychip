#!/usr/bin/env python3
"""Lane 4 job02: compact inventory numbers + stock GGUF location + tensor-class map.
Parses the GGUF header of the stock UD-Q4_K_M (first shard) in pure python and
classifies every tensor name. Also lists phase2 dir top-level with sizes."""
import json, os, struct, subprocess, time
os.nice(10); os.environ.setdefault("OMP_NUM_THREADS", "8")
def out(s=""): print(s, flush=True)
def run(cmd, timeout=300):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
rc, o = run("df -h /mnt/nvme-stage / | tail -n 3; echo ===; du -sh /mnt/nvme-stage/auth-work/phase2 /mnt/nvme-stage/auth-work/results /mnt/nvme-stage/auth-work/rocblas-merged 2>/dev/null; echo ===; ls -la /mnt/nvme-stage/auth-work/phase2/ | head -n 30; echo ===; ls -la /mnt/nvme-stage/auth-work/*.py /mnt/nvme-stage/auth-work/*.txt 2>/dev/null")
out("SIZES:\n" + o[:3500])
rc, o = run("ls -laR '~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF' 2>/dev/null | head -n 40; echo ===; find '~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF' -name '*.gguf' 2>/dev/null | head")
out("STOCK GGUF:\n" + o[:3000])

# --- GGUF header parse (v2/v3): tensor names + types + dims ---
def read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")
def parse(path):
    with open(path, "rb") as f:
        magic = f.read(4); assert magic == b"GGUF", magic
        ver = struct.unpack("<I", f.read(4))[0]
        nt, nkv = struct.unpack("<QQ", f.read(16))
        typesz = {0:4,1:4,2:2,3:2,4:4,5:4,6:4,7:1,8:8,9:8,10:8,11:4,12:8}
        for _ in range(nkv):
            read_str(f); vt = struct.unpack("<I", f.read(4))[0]
            if vt == 8: read_str(f)
            elif vt == 9:
                et = struct.unpack("<I", f.read(4))[0]; n = struct.unpack("<Q", f.read(8))[0]
                for _ in range(n):
                    if et == 8: read_str(f)
                    else: f.read(typesz.get(et, 8))
            else: f.read(typesz.get(vt, 8))
        tensors = []
        for _ in range(nt):
            name = read_str(f); nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack("<" + "Q"*nd, f.read(8*nd))
            tt = struct.unpack("<I", f.read(4))[0]; off = struct.unpack("<Q", f.read(8))[0]
            tensors.append((name, dims, tt))
        return ver, tensors
import glob
cands = glob.glob("~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/*.gguf") + \
        glob.glob("~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/**/*.gguf", recursive=True)
out("GGUF CANDIDATES: " + json.dumps(cands))
first = sorted(cands)[0] if cands else None
if first:
    ver, tensors = parse(first)
    out(f"PARSED {first} ver={ver} tensors_in_shard={len(tensors)}")
    import re, collections
    cls = collections.Counter(); examples = {}
    def classify(n):
        if "_hc_" in n or n.endswith("_hc_down.weight") or "_hc" in n: return "hyperconnection"
        if "ffn_gate_inp" in n or "ffn_down_exps" in n or "ffn_up_exps" in n or "ffn_gate_exps" in n or "_exps" in n: return "routed_experts"
        if "shared" in n: return "shared_expert"
        if "in_proj" in n or "out_proj" in n or "ssm" in n or "conv1d" in n or "dt_" in n or "_a." in n: return "deltanet"
        if "attn_q" in n or "attn_k" in n or "attn_v" in n or "attn_output" in n or "attn_qkv" in n: return "attention"
        return "other"
    for name, dims, tt in tensors:
        c = classify(name); cls[c] += 1; examples.setdefault(c, name)
    out("CLASS COUNTS (shard1): " + json.dumps(dict(cls)))
    out("EXAMPLES: " + json.dumps(examples))
    names = [t[0] for t in tensors]
    open("~/hunt-trunk-tensor-names-shard1.txt", "w").write("\n".join(names))
    # print distinct suffix patterns
    pats = collections.Counter()
    for n in names:
        p = re.sub(r"blk\.\d+", "blk.N", n); pats[p] += 1
    for p, c in sorted(pats.items()): out(f"PAT {c:4d} {p}")
out("JOB02 DONE")
