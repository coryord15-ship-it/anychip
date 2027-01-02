import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import json, sys, time
import numpy as np
try:
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
except Exception:
    pass

CONFIG = __CFG__  # {"protect": [names]}
PROTECT = set(CONFIG.get("protect", []))

OUTDIR = r"D:\our-exl3\doors"
GDIR = os.path.join(OUTDIR, "glimmer")
SHDIR = os.path.join(GDIR, "shadow")
PARTS = os.path.join(SHDIR, "parts")
sys.path.insert(0, r"D:\our-exl3\step1b")
sys.path.insert(0, OUTDIR)
import doors_lib as dl

MASTER = os.path.join(GDIR, "glimmer-master-f16.gguf")
ENCJ = os.path.join(SHDIR, "probe-enc.json")

def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def res(kind, **kw):
    print("RESULT " + json.dumps({"kind": kind, **kw}), flush=True)

def san(nm):
    return nm.replace("/", "_")

version, kvs, tensors, mbase = dl.gguf_read_full(MASTER)
enc = json.load(open(ENCJ))
hold = {"output.weight"}
smap = json.load(open(os.path.join(GDIR, "sensitivity-map.json")))
hold |= {r["name"] for r in smap["ranking"][:30]}

man = {}
for nm in sorted(hold):
    dims, ty, _ = tensors[nm]
    npar = 1
    for d in dims: npar *= d
    if nm in PROTECT:
        # protected: Q8_0 bytes of the ORIGINAL weights, chunked by rows
        pf = os.path.join(PARTS, san(nm) + ".pass.q8")
        W = dl.read_f16_any(MASTER, mbase, tensors[nm])
        with open(pf, "wb") as f:
            for r0 in range(0, W.shape[0], 8192):
                f.write(dl.q8_0_bytes(np.ascontiguousarray(W[r0:r0 + 8192])))
        del W
        man[nm] = {"part": pf, "len": os.path.getsize(pf), "type_id": 8, "dims": list(dims),
                   "recipe": False, "params": npar, "seconds": 0}
        log(f"PROTECT {nm}: q8-of-original {man[nm]['len']/2**20:.1f} MiB")
    else:
        e = enc[nm]
        man[nm] = {"part": e["part"], "len": e["len"], "type_id": 8, "dims": list(dims),
                   "recipe": True, "rel_l2": e["rel_l2"], "params": npar,
                   "seconds": e["seconds"]}
        log(f"RECIPE {nm}: rel_l2={e['rel_l2']:.5f}")
with open(os.path.join(SHDIR, "manifest-holdout.json"), "w") as f:
    json.dump(man, f, indent=1)
res("holdout_manifest", entries=len(man), protected=sorted(PROTECT))
print("PROGRESS label=glimmer-holdout done=1 total=1 value=done", flush=True)
log("=== GLIMMER HOLDOUT DONE (status=done) ===")
