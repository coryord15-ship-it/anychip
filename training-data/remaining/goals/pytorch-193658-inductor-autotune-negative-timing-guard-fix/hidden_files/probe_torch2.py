# Probe 2: step-by-step torch layout check on the job interpreter (Python312).
import json
import os
import subprocess
import sys

PY = r"~\AppData\Local\Programs\Python\Python312\python.exe"

STEPS = r'''
import sys
print("STEP python", sys.version.split()[0], flush=True)
import torch
print("STEP torch", torch.__version__, torch.version.hip, flush=True)
import os
root = os.path.dirname(torch.__file__)
print("STEP root", root, flush=True)
for rel in ("_inductor/runtime/benchmarking.py",
            "_inductor/runtime/coordinate_descent_tuner.py"):
    p = os.path.join(root, *rel.split("/"))
    print("STEP exists", rel, os.path.exists(p), flush=True)
    if os.path.exists(p):
        txt = open(p, encoding="utf-8", errors="replace").read()
        marks = {}
        for m in ("get_event_pairs_min_timing", "IS_WINDOWS",
                  "has_improvement", "def autotune"):
            marks[m] = (m in txt)
        print("STEP marks", rel, marks, flush=True)
print("STEP device_count", torch.cuda.device_count(), flush=True)
if torch.cuda.device_count():
    p0 = torch.cuda.get_device_properties(0)
    print("STEP dev0", p0.name, getattr(p0, "gcnArchName", "?"), flush=True)
print("STEP done", flush=True)
'''


def main():
    out = subprocess.run([PY, "-c", STEPS], capture_output=True, text=True,
                         timeout=600)
    print("RC", out.returncode, flush=True)
    print("STDOUT_BEGIN", flush=True)
    print(out.stdout, flush=True)
    print("STDOUT_END", flush=True)
    print("STDERR_TAIL", (out.stderr or "")[-1500:], flush=True)
    print("=== FIX193658 TORCH PROBE2 DONE (status=done) ===", flush=True)


main()
