# Probe: enumerate Windows pythons with torch+HIP and check inductor layout.
import glob
import json
import subprocess
import sys

PROBE = r'''
import json, os
import torch
root = os.path.dirname(torch.__file__)
def has(rel, *marks):
    p = os.path.join(root, *rel.split("/"))
    if not os.path.exists(p):
        return {"exists": False}
    txt = open(p, encoding="utf-8", errors="replace").read()
    return {"exists": True, "size": len(txt),
            "marks": {m: (m in txt) for m in marks}}
print("TORCH_JSON " + json.dumps({
    "v": torch.__version__, "hip": torch.version.hip,
    "root": root,
    "benchmarking": has("_inductor/runtime/benchmarking.py",
                        "get_event_pairs_min_timing", "IS_WINDOWS"),
    "tuner": has("_inductor/runtime/coordinate_descent_tuner.py",
                 "has_improvement", "def autotune"),
    "devices": [torch.cuda.get_device_properties(i).name
                for i in range(torch.cuda.device_count())],
}), flush=True)
'''


def main():
    candidates = []
    for pat in (r"D:\tools\*\Scripts\python.exe", r"D:\*\Scripts\python.exe",
                r"C:\Python*\python.exe",
                r"~\AppData\Local\Programs\Python\*\python.exe"):
        candidates.extend(glob.glob(pat))
    candidates.append(sys.executable)
    seen = set()
    for py in candidates:
        if py in seen:
            continue
        seen.add(py)
        try:
            out = subprocess.run([py, "-c", PROBE], capture_output=True,
                                 text=True, timeout=180)
            line = next((l for l in out.stdout.splitlines()
                         if l.startswith("TORCH_JSON")), None)
            if line:
                print("RESULT", py, line[len("TORCH_JSON "):], flush=True)
            else:
                print("RESULT", py, "no-torch-or-error",
                      (out.stderr or "")[-200:].replace("\n", " "), flush=True)
        except Exception as e:
            print("RESULT", py, "probe-exception", repr(e), flush=True)
    print("=== FIX193658 TORCH PROBE DONE (status=done) ===", flush=True)


main()
