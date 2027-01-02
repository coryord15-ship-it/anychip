#!/usr/bin/env python3
import os, sys
try:
    import numpy  # noqa: F401
except ImportError:
    if not os.environ.get("LD_REEXEC"):
        os.environ["LD_REEXEC"] = "1"
        os.execv("/usr/bin/python3",
                 ["/usr/bin/python3", os.path.abspath(__file__)])
    raise
sys.path.insert(0, "~/src/llama.cpp/gguf-py")
from gguf import GGUFReader
os.nice(10)
r = GGUFReader("/mnt/nvme-stage/auth-work/phase2/qwen4-f16.gguf")
SKIP = {"token_embd.weight", "output.weight"}
shown = 0
for t in r.tensors:
    if t.name in SKIP or "weight" not in t.name or len(t.shape) < 2:
        continue
    print(f"{t.name}: gguf_shape={tuple(t.shape)} "
          f"data_shape={t.data.shape} dtype={t.data.dtype} "
          f"n_elem={t.data.size}")
    shown += 1
    if shown >= 6:
        break
big = sorted(((t.data.size, t.name) for t in r.tensors),
             reverse=True)[:4]
print("largest tensors:", big)
print("=== done ===")
