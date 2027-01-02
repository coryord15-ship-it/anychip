# n9-build-diag.py -- rebuild incrementally, save full log, print
# the first error contexts. ASCII only.
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"D:\YourProject\moe-arm2\pr32395-build"
BUILD = os.path.join(ROOT, "build")
LOG = os.path.join(ROOT, "build-log.txt")

cmd = ["cmake", "--build", BUILD, "--config", "Release",
       "--target", "llama-bench", "--parallel"]
r = subprocess.run(cmd, timeout=3300, capture_output=True,
                   text=True)
out = (r.stdout or "") + (r.stderr or "")
with open(LOG, "w", errors="replace") as f:
    f.write(out)
print("BUILD rc:", r.returncode, "log bytes:", len(out),
      flush=True)
lines = out.splitlines()
hits = [i for i, ln in enumerate(lines) if "error" in ln.lower()]
print("error lines:", len(hits), flush=True)
shown = 0
for i in hits:
    if shown >= 3:
        break
    print(f"--- context at line {i} ---", flush=True)
    for ln in lines[max(0, i - 3):i + 4]:
        print("   ", ln, flush=True)
    shown += 1
for cand in (os.path.join(BUILD, "bin", "Release",
                          "llama-bench.exe"),):
    print(cand, "exists:", os.path.isfile(cand), flush=True)
print("\nN9-BUILD-DIAG DONE", flush=True)
