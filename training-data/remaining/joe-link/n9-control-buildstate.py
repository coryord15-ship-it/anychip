# n9-control-buildstate.py -- is the control build actually
# running on the PC? Check compiler processes + build artifacts.
# Read-only. ASCII only.
import os
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"D:\YourProject\moe-arm2\pr32395-build"
BUILDB = os.path.join(ROOT, "build-base")

out = subprocess.run(["tasklist"], capture_output=True, text=True,
                     timeout=60).stdout.lower()
names = ("cmake.exe", "msbuild.exe", "cl.exe", "link.exe",
         "ninja.exe", "python.exe")
print("procs:", [n for n in names if n in out], flush=True)

for cand in (os.path.join(BUILDB, "bin", "Release",
                          "llama-bench.exe"),
             os.path.join(BUILDB, "bin", "llama-bench.exe")):
    print(cand, "exists:", os.path.isfile(cand), flush=True)

logf = os.path.join(ROOT, "build-base-log.txt")
print("build-base-log exists:", os.path.isfile(logf), flush=True)

objs = 0
newest = 0.0
for dirpath, _dirs, files in os.walk(BUILDB):
    for fn in files:
        if fn.endswith((".obj", ".cpp", ".spv")):
            objs += 1
            try:
                mt = os.path.getmtime(os.path.join(dirpath, fn))
                if mt > newest:
                    newest = mt
            except OSError:
                pass
print("obj/gen files under build-base:", objs, flush=True)
print("newest mtime age (s):",
      round(time.time() - newest, 1) if newest else None,
      flush=True)
print("N9-CONTROL-BUILDSTATE DONE", flush=True)
