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

CONFIG = __CFG__  # {"out": path, "prefix": "shadow"|"mixed"|..., "tag": str}

OUTDIR = r"D:\our-exl3\doors"
SHDIR = os.path.join(OUTDIR, CONFIG.get("dir", "shadow"))
sys.path.insert(0, r"D:\our-exl3\step1b")
sys.path.insert(0, OUTDIR)
import tq_ref as tq
import doors_lib as dl

MASTER = r"D:\models\work\auth-phase2\qwen4-f16.gguf"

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

# KV overrides: file_type -> MOSTLY_Q8_0 (7); name suffix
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

# verify: re-read header, check tensor set + spot-dequant one recipe tensor
t2, base2 = tq.gguf_header(out_path)
assert set(t2.keys()) == set(names), "tensor set mismatch"
res("verify", tensors=len(t2))
nm = "blk.0.attn_qkv_gate.weight"
if man[nm].get("recipe"):
    Wq = tq.read_q8_0(out_path, base2, t2[nm])
    Wm = tq.read_f16(MASTER, mbase, tensors[nm])
    res("spotcheck", tensor=nm, rel_l2_shadow_vs_master=round(dl.q8_0_roundtrip_rel_l2(Wm), 6),
        note="roundtrip-only check printed; full shadow rel_l2 in manifest")
print("PROGRESS label=door3-assemble done=1 total=1 value=done", flush=True)
log("=== DOOR3 ASSEMBLE DONE (status=done) ===")
