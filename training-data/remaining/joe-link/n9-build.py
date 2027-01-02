# n9-build.py -- N9 job B: build llama-bench (Release) from the
# PR #32395 branch build tree. ASCII only.
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"D:\YourProject\moe-arm2\pr32395-build"
BUILD = os.path.join(ROOT, "build")

cmd = ["cmake", "--build", BUILD, "--config", "Release",
       "--target", "llama-bench", "--parallel"]
print("+", " ".join(cmd), flush=True)
r = subprocess.run(cmd, timeout=3300, capture_output=True,
                   text=True)
out = (r.stdout or "") + (r.stderr or "")
lines = out.splitlines()
for line in lines[-30:]:
    print("   ", line, flush=True)
print("BUILD rc:", r.returncode, flush=True)
errs = [ln for ln in lines if "error" in ln.lower()]
for ln in errs[:15]:
    print("ERR:", ln, flush=True)

for cand in (os.path.join(BUILD, "bin", "Release",
                          "llama-bench.exe"),
             os.path.join(BUILD, "bin", "llama-bench.exe")):
    print(cand, "exists:", os.path.isfile(cand), flush=True)
print("\nN9-BUILD DONE", flush=True)
