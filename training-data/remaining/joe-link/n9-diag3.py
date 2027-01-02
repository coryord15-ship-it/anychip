# n9-diag3.py -- why did SPIRV-Headers install produce nothing?
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SPV = r"D:\YourProject\moe-arm2\pr32395-build\deps\SPIRV-Headers"
INST = r"D:\YourProject\moe-arm2\pr32395-build\deps\spirv-headers"
print("SPV dir:", os.path.isdir(SPV), flush=True)
print("build dir:", os.path.isdir(os.path.join(SPV, "build")),
      flush=True)
print("inst dir:", os.path.isdir(INST), flush=True)
if os.path.isdir(SPV):
    print("SPV top:", sorted(os.listdir(SPV))[:20], flush=True)

r = subprocess.run(
    ["cmake", "-S", SPV, "-B", os.path.join(SPV, "build"),
     "-DCMAKE_INSTALL_PREFIX=" + INST],
    capture_output=True, text=True, timeout=600)
print("configure rc:", r.returncode, flush=True)
print(((r.stdout or "") + (r.stderr or ""))[-1500:], flush=True)
r = subprocess.run(
    ["cmake", "--install", os.path.join(SPV, "build")],
    capture_output=True, text=True, timeout=600)
print("install rc:", r.returncode, flush=True)
print(((r.stdout or "") + (r.stderr or ""))[-1200:], flush=True)
for cur, dirs, files in os.walk(INST):
    for f in files:
        if "onfig" in f:
            print("cfg:", os.path.join(cur, f), flush=True)
print("\nN9-DIAG3 DONE", flush=True)
