# moe-arm2-toolchain.py -- can this PC build the fork?
# Check git / cmake / ninja / MSVC / clang availability.
# ASCII only.
import os
import shutil
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

for tool in ("git", "cmake", "ninja", "cl", "clang", "clang++",
             "python"):
    print(f"{tool}: {shutil.which(tool)}", flush=True)

for cmd in (["git", "--version"], ["cmake", "--version"]):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=30)
        print(cmd[0], "->", (r.stdout or r.stderr).splitlines()[0],
              flush=True)
    except Exception as e:
        print(cmd[0], "failed:", repr(e), flush=True)

print("\n=== Visual Studio installs ===", flush=True)
vswhere = (r"C:\Program Files (x86)\Microsoft Visual Studio"
           r"\Installer\vswhere.exe")
if os.path.isfile(vswhere):
    r = subprocess.run([vswhere, "-all", "-property",
                        "installationPath"],
                       capture_output=True, text=True, timeout=30)
    print(r.stdout, flush=True)
else:
    print("no vswhere", flush=True)
for base in (r"C:\Program Files\Microsoft Visual Studio",
             r"C:\Program Files (x86)\Microsoft Visual Studio",
             r"C:\Program Files\CMake", r"C:\Program Files\Git"):
    print(base, "exists:", os.path.isdir(base), flush=True)

print("\n=== internet check (github) ===", flush=True)
try:
    r = subprocess.run(["git", "ls-remote",
                        "https://github.com/adrianhoehne/llama.cpp",
                        "HEAD"], capture_output=True, text=True,
                       timeout=60)
    print("ls-remote rc:", r.returncode, flush=True)
    print((r.stdout or "")[:200], flush=True)
    print((r.stderr or "")[:300], flush=True)
except Exception as e:
    print("ls-remote failed:", repr(e), flush=True)

print("\nTOOLCHAIN DONE", flush=True)
