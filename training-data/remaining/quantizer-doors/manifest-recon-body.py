import json, os, sys
import numpy as np
CONFIG = __CFG__
OUTDIR = r"D:\our-exl3\doors"
SHDIR = os.path.join(OUTDIR, "shadow")
sys.path.insert(0, r"D:\our-exl3\step1b")
sys.path.insert(0, OUTDIR)
import doors_lib as dl

MASTER = r"D:\models\work\auth-phase2\qwen4-f16.gguf"
version, kvs, tensors, mbase = dl.gguf_read_full(MASTER)
names = list(tensors.keys())
NSH = 24
out = {}
for s in range(NSH):
    man_path = os.path.join(SHDIR, f"manifest-{s}.json")
    man = {}
    if os.path.exists(man_path):
        man = json.load(open(man_path))
    todo = [nm for i, nm in enumerate(names)
            if dl.recipe_eligible(nm, tensors[nm][0], tensors[nm][1])
            and i % NSH == s and nm not in man]
    out[s] = {"done": len(man), "remaining": len(todo),
              "remaining_params": int(sum(int(np.prod(tensors[nm][0])) for nm in todo))}
asm = os.path.join(SHDIR, "qwen4-door3-shadow-q8.gguf")
out["assembled"] = os.path.exists(asm)
out["assembled_bytes"] = os.path.getsize(asm) if os.path.exists(asm) else 0
print("RESULT " + json.dumps({"kind": "recon", "shards": out}), flush=True)
print("PROGRESS label=door3-recon done=1 total=1 value=done", flush=True)
