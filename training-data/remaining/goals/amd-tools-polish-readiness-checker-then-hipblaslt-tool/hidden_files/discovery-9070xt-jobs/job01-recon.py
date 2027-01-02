#!/usr/bin/env python3
"""Discovery 9070XT - job 1: recon.
Mount check, python/numpy, GGUF inventory (both shards), gguf-py
presence, HIP device order, bypass package, VRAM baseline.
Read-only except the possible read-only mount of /mnt/win-c."""
import os, struct, subprocess, sys, time

def hb(msg):
    print(f"[hb {time.strftime('%H:%M:%S')}] {msg}", flush=True)

def run(cmd, **kw):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, **kw)

# --- orphan-grandchild pkill preamble (separate bracket-trick calls) ---
for pat in ("llama-serve[r]", "ggml-rpc-serve[r]", "llama-benc[h]", "llama-cli", "proof120[1]"):
    run(f"pkill -f '{pat}'")
hb("pkill preamble done")

# --- mount check ---
GGUF1 = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
GGUF2 = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"
GPTOSS_HINT = "~/.lmstudio/models"

if not os.path.exists(GGUF1):
    hb("/mnt/win-c not mounted or file missing - attempting recorded mount recipe")
    r = run("sudo mount -t ntfs3 -o ro /dev/nvme0n1p3 /mnt/win-c")
    hb(f"mount rc={r.returncode} out={r.stdout.strip()[:200]} err={r.stderr.strip()[:200]}")
else:
    hb("/mnt/win-c already mounted (gguf shard 1 visible)")

for p in (GGUF1, GGUF2):
    if os.path.exists(p):
        hb(f"stat {os.path.basename(p)} size={os.path.getsize(p)}")
    else:
        hb(f"MISSING {p}")

# verify drive identity by listing the models dir
r = run(f"ls '{GPTOSS_HINT}' 2>/dev/null | head -20")
hb("models dir listing: " + " | ".join(r.stdout.strip().splitlines()))

# --- python / numpy on the box ---
r = run("python3 -c \"import sys, numpy; print(sys.version.split()[0], 'numpy', numpy.__version__)\"")
hb("box python: " + (r.stdout.strip() or ("FAIL " + r.stderr.strip()[:300])))

# --- gguf-py presence ---
for cand in ("~/src/llama.cpp/gguf-py", "~/src/llama.cpp/gguf-py/gguf"):
    hb(f"gguf-py check {cand}: {'EXISTS' if os.path.isdir(cand) else 'absent'}")
r = run("ls ~/src/llama.cpp/ 2>/dev/null | head -30")
hb("llama.cpp dir: " + " | ".join(r.stdout.strip().splitlines()))

# --- GGUF header parse ---
GGML_TYPES = {0:"F32",1:"F16",2:"Q4_0",3:"Q4_1",4:"Q4_2",5:"Q4_3",6:"Q5_0",7:"Q5_1",
              8:"Q8_0",9:"Q8_1",10:"Q2_K",11:"Q3_K",12:"Q4_K",13:"Q5_K",14:"Q6_K",
              15:"Q8_K",16:"I8",17:"I16",18:"I32",19:"BF16"}
KV_TYPES = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}  # fixed-size kv value types

def parse_gguf(path):
    with open(path, "rb") as f:
        data = f.read(1 << 26)  # 64 MiB header window (UD metadata is large)
    assert data[:4] == b"GGUF", "bad magic"
    ver, = struct.unpack_from("<I", data, 4)
    n_tensors, n_kv = struct.unpack_from("<QQ", data, 8)
    off = 24
    def rd_str(o):
        n, = struct.unpack_from("<Q", data, o); o += 8
        s = data[o:o+n].decode("utf-8", "replace"); o += n
        return s, o
    meta = {}
    for _ in range(n_kv):
        key, off = rd_str(off)
        t, = struct.unpack_from("<I", data, off); off += 4
        if t == 8:
            v, off = rd_str(off); meta[key] = v
        elif t == 9:
            et, cnt = struct.unpack_from("<IQ", data, off); off += 12
            esz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,8:8,10:8,11:8,12:8}[et]
            if et == 8:
                for _ in range(cnt):
                    _, off = rd_str(off)
            else:
                off += esz * cnt
            meta[key] = f"<array {et} x{cnt}>"
        else:
            sz = KV_TYPES[t]
            v, = struct.unpack_from("<" + {1:"B",2:"H",4:"I",8:"Q"}[sz], data, off)
            off += sz
            meta[key] = v
    tensors = []
    for _ in range(n_tensors):
        name, off = rd_str(off)
        nd, = struct.unpack_from("<I", data, off); off += 4
        dims = struct.unpack_from("<" + "Q"*nd, data, off); off += 8*nd
        t, o64 = struct.unpack_from("<IQ", data, off); off += 12
        tensors.append((name, GGML_TYPES.get(t, f"type{t}"), dims, o64))
    return ver, meta, tensors

for path in (GGUF1, GGUF2):
    if not os.path.exists(path):
        continue
    ver, meta, tensors = parse_gguf(path)
    hb(f"== {os.path.basename(path)}: gguf v{ver}, {len(tensors)} tensors, "
       f"name={meta.get('general.name')!r} arch={meta.get('general.architecture')!r} "
       f"alignment={meta.get('general.alignment')}")
    from collections import Counter
    hb("type counts: " + str(dict(Counter(t[1] for t in tensors))))
    for name, t, dims, o64 in tensors:
        if any(k in name for k in ("embd", "attn_q", "attn_k", "attn_v", "attn_output",
                                   "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps",
                                   "ffn_gate_inp", "output.")):
            ne = 1
            for d in dims: ne *= d
            hb(f"  T {name} {t} dims={dims} elems={ne}")

# --- HIP devices ---
r = run("/opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:|Marketing' | head -30")
hb("rocminfo:\n" + r.stdout.strip()[:1500])
r = run("ls ~/hipblaslt-bypass-gfx1201/ 2>/dev/null")
hb("bypass pkg on box: " + (" | ".join(r.stdout.strip().splitlines()) or "ABSENT"))
r = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU|Used' | head -12")
hb("vram baseline:\n" + r.stdout.strip()[:600])
hb("RECON DONE")
