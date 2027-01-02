# n9-control-buildlog.py -- tail of the control build log + exe
# facts + whether MSBuild is still running. Read-only. ASCII.
import os
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"D:\YourProject\moe-arm2\pr32395-build"
BUILDB = os.path.join(ROOT, "build-base")
LOGF = os.path.join(ROOT, "build-base-log.txt")
EXE = os.path.join(BUILDB, "bin", "Release", "llama-bench.exe")

out = subprocess.run(["tasklist"], capture_output=True, text=True,
                     timeout=60).stdout.lower()
print("msbuild running:", "msbuild.exe" in out,
      "| cmake running:", "cmake.exe" in out, flush=True)

if os.path.isfile(EXE):
    st = os.stat(EXE)
    print("exe size:", st.st_size, "age (s):",
          round(time.time() - st.st_mtime, 1), flush=True)
else:
    print("exe missing", flush=True)

if os.path.isfile(LOGF):
    with open(LOGF, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    print("log lines:", len(lines), flush=True)
    for ln in lines[-20:]:
        print("   ", ln, flush=True)
    errs = [ln for ln in lines if "error" in ln.lower()]
    print("error lines:", len(errs), flush=True)
    for ln in errs[:10]:
        print("ERR:", ln, flush=True)
else:
    print("log missing", flush=True)
print("N9-CONTROL-BUILDLOG DONE", flush=True)
