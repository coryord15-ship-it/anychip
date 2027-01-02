import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import json, sys, time, glob, shutil
import numpy as np
try:
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
except Exception:
    pass

def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def res(kind, **kw):
    print("RESULT " + json.dumps({"kind": kind, **kw}), flush=True)

OUTDIR = r"D:\our-exl3\doors"
os.makedirs(OUTDIR, exist_ok=True)
LIBDIR = r"D:\our-exl3\step1b"
sys.path.insert(0, LIBDIR)
import tq_ref as tq

# ---- 1. master inventory ----
MASTER = r"D:\models\work\auth-phase2\qwen4-f16.gguf"
log(f"master exists: {os.path.exists(MASTER)} size={os.path.getsize(MASTER) if os.path.exists(MASTER) else None}")
tensors, base = tq.gguf_header(MASTER)
inv = {}
tot = 0
for nm, (dims, ty, off) in tensors.items():
    n = int(np.prod(dims)) if dims else 0
    tot += n
    inv[nm] = {"dims": [int(d) for d in dims], "type": ty, "n": n}
with open(os.path.join(OUTDIR, "master-inventory.json"), "w") as f:
    json.dump(inv, f, indent=1)
res("inventory", n_tensors=len(inv), total_params=tot)
# class summary: strip blk.<n>. prefix and trailing expert dim
from collections import Counter, defaultdict
cls = Counter(); clsn = defaultdict(int)
for nm, d in inv.items():
    parts = nm.split(".")
    if parts[0] == "blk":
        key = "blk.*." + ".".join(parts[2:])
    else:
        key = nm
    cls[key] += 1; clsn[key] += d["n"]
for k in sorted(cls):
    res("class", name=k, count=cls[k], params=clsn[k])

# ---- 2. codebook present ----
for p in [r"D:\our-exl3\codebook\codebook_trellis_shared_had.npy",
          r"D:\our-exl3\codebook\codebook_trellis_shared_raw.npy"]:
    log(f"codebook {p}: {os.path.exists(p)}")

# ---- 3. models inventory ----
for root in [r"D:\models", r"D:\models\llm", r"D:\models\work"]:
    if os.path.isdir(root):
        for p in glob.glob(os.path.join(root, "**", "*.gguf"), recursive=True):
            try:
                sz = os.path.getsize(p)
            except Exception:
                sz = -1
            res("gguf", path=p, size=sz)

# ---- 4. llama.cpp builds ----
for pat in [r"D:\tools\*\build\bin\llama-server.exe", r"D:\tools\*\bin\llama-server.exe",
            r"D:\llama*\**\llama-server.exe", r"D:\tools\llama*\build\bin\llama-server.exe"]:
    for p in glob.glob(pat, recursive=True):
        res("server_bin", path=p)
for pat in [r"D:\tools\*\build\bin\llama-perplexity.exe"]:
    for p in glob.glob(pat, recursive=True):
        res("ppl_bin", path=p)

# ---- 4b. auth-phase2 contents + torch + llama binaries ----
AP = r"D:\models\work\auth-phase2"
if os.path.isdir(AP):
    for p in sorted(glob.glob(os.path.join(AP, "*"))):
        res("authphase2", path=p, isdir=os.path.isdir(p),
            size=(os.path.getsize(p) if os.path.isfile(p) else -1))
    for p in glob.glob(os.path.join(AP, "**", "*.safetensors"), recursive=True)[:20]:
        res("safetensors", path=p, size=os.path.getsize(p))
try:
    import torch
    res("torch", ok=True, version=torch.__version__)
except Exception as e:
    res("torch", ok=False, err=str(e)[:120])
for pat in [r"D:\tools\*\build\bin\llama-cli.exe", r"D:\tools\*\build\bin\llama-bench.exe",
            r"D:\tools\*\build\bin\llama-debug.exe", r"D:\tools\*\build\bin\llama-perplexity.exe"]:
    for p in glob.glob(pat, recursive=True):
        res("llama_bin", path=p)
tl = sorted(glob.glob(r"D:\tools\*"))
res("tools_dirs", dirs=[os.path.basename(x) for x in tl][:60])

# ---- 5. python env ----
res("python", version=sys.version.split()[0], numpy=np.__version__)
try:
    import gguf
    res("gguf_py", ok=True, version=getattr(gguf, "__version__", "?"))
except Exception as e:
    res("gguf_py", ok=False, err=str(e)[:120])
for cand in [r"C:\Python314\python.exe"]:
    log(f"py candidate {cand}: {os.path.exists(cand)}")

# ---- 6. disk / ram ----
du = shutil.disk_usage("D:\\")
res("disk", free_gb=round(du.free / 2**30, 1), total_gb=round(du.total / 2**30, 1))
try:
    import psutil
    vm = psutil.virtual_memory()
    res("ram", total_gb=round(vm.total / 2**30, 1), avail_gb=round(vm.available / 2**30, 1))
except Exception as e:
    log(f"psutil: {e}")

print("PROGRESS label=doors-recon done=1 total=1 value=done", flush=True)
log("=== QUANTIZER DOORS RECON DONE (status=done) ===")
