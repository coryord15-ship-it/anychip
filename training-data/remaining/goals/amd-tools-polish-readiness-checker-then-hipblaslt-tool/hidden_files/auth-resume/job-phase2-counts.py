#!/usr/bin/env python3
"""F16 master tensor counts (milestone record). The agent's job
interpreter lacks numpy; re-exec under /usr/bin/python3 if so."""
import os, sys

try:
    import numpy  # noqa: F401
except ImportError:
    if not os.environ.get("COUNTS_REEXEC"):
        os.environ["COUNTS_REEXEC"] = "1"
        os.execv("/usr/bin/python3",
                 ["/usr/bin/python3", os.path.abspath(__file__)])
    raise

import json
sys.path.insert(0, "~/src/llama.cpp/gguf-py")
from gguf import GGUFReader

r = GGUFReader("/mnt/nvme-stage/auth-work/phase2/qwen4-f16.gguf")
SKIP = {"token_embd.weight", "output.weight"}
dmg = [t for t in r.tensors if t.name not in SKIP
       and "weight" in t.name and len(t.shape) >= 2]
import collections
kinds = collections.Counter()
for t in dmg:
    if "exps" in t.name:
        kinds["expert_3d"] += 1
    elif len(t.shape) == 2:
        kinds["dense_2d"] += 1
    else:
        kinds[f"other_{len(t.shape)}d"] += 1
print(json.dumps({
    "tensors_total": len(r.tensors),
    "damage_set": len(dmg),
    "damage_kinds": dict(kinds),
    "sample_names": [t.name for t in dmg[:3]],
    "first_tensor_data_offset_attr": hasattr(dmg[0], "data_offset"),
}, indent=1))
print("=== done ===")
