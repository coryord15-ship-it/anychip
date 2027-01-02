import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import os, json, time, glob, shutil, subprocess

def res(kind, **kw):
    print("RESULT " + json.dumps({"kind": kind, **kw}), flush=True)

res("python", version=sys.version.split()[0], exe=sys.executable)
try:
    import torch
    res("torch", version=torch.__version__, file=torch.__file__)
except Exception as e:
    res("torch", error=str(e)[:200])
try:
    import numpy as np
    res("numpy", version=np.__version__)
except Exception as e:
    res("numpy", error=str(e)[:200])

for d in (r"D:", r"C:"):
    try:
        u = shutil.disk_usage(d)
        res("disk", drive=d, free_gib=round(u.free / 2**30, 1), total_gib=round(u.total / 2**30, 1))
    except Exception as e:
        res("disk", drive=d, error=str(e)[:120])

DOORS = r"D:\our-exl3\doors"
res("doors_dir", exists=os.path.isdir(DOORS),
    entries=sorted(os.listdir(DOORS)) if os.path.isdir(DOORS) else [])
SH = os.path.join(DOORS, "shadow")
if os.path.isdir(SH):
    mans = {}
    for fn in sorted(os.listdir(SH)):
        if fn.startswith("manifest") and fn.endswith(".json"):
            try:
                mans[fn] = len(json.load(open(os.path.join(SH, fn))))
            except Exception as e:
                mans[fn] = f"ERR {e}"[:80]
    parts = os.path.join(SH, "parts")
    nparts = 0; pbytes = 0
    if os.path.isdir(parts):
        for fn in os.listdir(parts):
            nparts += 1; pbytes += os.path.getsize(os.path.join(parts, fn))
    res("shadow_state", manifests=mans, parts=nparts, parts_gib=round(pbytes / 2**30, 2),
        files=sorted(f for f in os.listdir(SH) if not f.startswith("manifest"))[:20])
else:
    res("shadow_state", exists=False)
res("door1_classes", exists=os.path.exists(os.path.join(DOORS, "door1-classes.json")))

# champion Q4_K_M hunt
hits = []
for pat in (r"D:\models\**\*Q4_K_M*.gguf", r"D:\models\**\*q4_k_m*.gguf", r"E:\**\*Q4_K_M*.gguf"):
    try:
        hits += glob.glob(pat, recursive=True)
    except Exception:
        pass
res("champion_candidates", hits=[(h, round(os.path.getsize(h) / 2**30, 2)) for h in sorted(set(hits))])
for d in (r"D:\models\llm", r"D:\models"):
    if os.path.isdir(d):
        res("models_dir", dir=d, entries=sorted(os.listdir(d))[:40])

# processes that would collide
try:
    out = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True, timeout=60).stdout
    procs = sorted({ln.split('","')[0].strip('"') for ln in out.splitlines()
                    if any(k in ln.lower() for k in ("llama", "lm studio", "lmstudio"))})
    res("procs", llama_related=procs)
except Exception as e:
    res("procs", error=str(e)[:120])

# lib sources (the encode internals the profiler timed)
sys.path.insert(0, r"D:\our-exl3\step1b")
sys.path.insert(0, DOORS)
try:
    import inspect
    import step1b_lib as lib
    import tq_ref as tq
    res("lib_consts", D=tq.D, NSUB=tq.NSUB, SUB=tq.SUB)
    for fn_name, fn in (("subset_topm_fast", lib.subset_topm_fast),
                        ("_subset_nearest", tq._subset_nearest),
                        ("encode_viterbi_tables", lib.encode_viterbi_tables)):
        try:
            src = inspect.getsource(fn)
        except Exception as e:
            src = f"ERR {e}"
        print(f"=== SOURCE {fn_name} ({len(src)} chars) ===", flush=True)
        print(src[:7000], flush=True)
        print(f"=== END SOURCE {fn_name} ===", flush=True)
except Exception as e:
    import traceback; traceback.print_exc()
    res("lib_error", err=str(e)[:200])

print("PROGRESS label=doors-recon3 done=1 total=1 value=done", flush=True)
print("=== DOORS RECON3 DONE (status=done) ===", flush=True)
