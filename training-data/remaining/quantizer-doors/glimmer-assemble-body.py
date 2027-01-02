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

CONFIG = __CFG__  # {"out": path, "tag": str}

OUTDIR = r"D:\our-exl3\doors"
GDIR = os.path.join(OUTDIR, "glimmer")
SHDIR = os.path.join(GDIR, "shadow")
sys.path.insert(0, r"D:\our-exl3\step1b")
sys.path.insert(0, OUTDIR)
import tq_ref as tq
import doors_lib as dl

MASTER = os.path.join(GDIR, "glimmer-master-f16.gguf")

def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def res(kind, **kw):
    print("RESULT " + json.dumps({"kind": kind, **kw}), flush=True)

version, kvs, tensors, mbase = dl.gguf_read_full(MASTER)
names = list(tensors.keys())

man = {}
for fn in sorted(os.listdir(SHDIR)):
    if fn.startswith("manifest") and fn.endswith(".json"):
        part = json.load(open(os.path.join(SHDIR, fn)))
        for k, v in part.items():
            assert k not in man, f"duplicate manifest entry {k}"
            man[k] = v
missing = [nm for nm in names if nm not in man]
res("manifest", entries=len(man), tensors=len(names), missing=len(missing), missing_names=missing[:10])
assert not missing, f"missing tensors: {missing[:10]}"

kvs2 = []
for nm, t, v in kvs:
    if nm == "general.file_type":
        v = 7
    if nm == "general.name" and isinstance(v, str):
        v = v + " " + CONFIG["tag"]
    kvs2.append((nm, t, v))

entries = []
tot_recipe_params = 0; tot_params = 0; wsum = 0.0
for nm in names:
    m = man[nm]
    e = {"name": nm, "dims": m["dims"], "type_id": m["type_id"]}
    if "part" in m:
        e["src"] = m["part"]; e["src_off"] = 0; e["len"] = m["len"]
    else:
        e["src"] = m["src"]; e["src_off"] = m["src_off"]; e["len"] = m["len"]
    entries.append(e)
    tot_params += m["params"]
    if m.get("recipe"):
        tot_recipe_params += m["params"]
        wsum += m["rel_l2"] ** 2 * m["params"]

out_path = CONFIG["out"]
t0 = time.time()
total = dl.gguf_write_file(out_path, version, kvs2, entries)
log(f"wrote {out_path}: {total/2**30:.2f} GiB in {time.time()-t0:.0f}s")
res("assembled", path=out_path, size=total, recipe_params=tot_recipe_params,
    total_params=tot_params, recipe_weighted_rel_l2=round((wsum / max(tot_recipe_params, 1)) ** 0.5, 5))

# verify: re-read header, check tensor set, true rel_l2 spot-check on the first recipe tensor
t2, base2 = tq.gguf_header(out_path)
assert set(t2.keys()) == set(names), "tensor set mismatch"
res("verify", tensors=len(t2))
spot = next(nm for nm in sorted(names) if man[nm].get("recipe") and len(man[nm]["dims"]) == 2)
Wq = tq.read_q8_0(out_path, base2, t2[spot])
Wm = tq.read_f16(MASTER, mbase, tensors[spot])
rel = float((((Wq - Wm) ** 2).sum() / (Wm ** 2).sum()) ** 0.5)
res("spotcheck", tensor=spot, rel_l2_shadow_vs_master=round(rel, 5),
    manifest_rel_l2=round(man[spot]["rel_l2"], 5))
print("PROGRESS label=glimmer-assemble done=1 total=1 value=done", flush=True)
log("=== GLIMMER ASSEMBLE DONE (status=done) ===")
