# moe-arm2-help.py -- inspect the newest ROCm backend dir and
# dump the MoE-relevant --help lines from its llama-server/cli.
# ASCII only.
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

USER = r"~"
BACKEND = os.path.join(
    USER, ".lmstudio", "extensions", "backends",
    "llama.cpp-win-x86_64-amd-rocm-avx2-2.83.0")
VENDOR_BIN = os.path.join(
    USER, ".lmstudio", "extensions", "backends", "vendor",
    "win-llama-rocm-vendor-v6", "bin")

print("=== backend dir ===", flush=True)
print(BACKEND, "exists:", os.path.isdir(BACKEND), flush=True)
if os.path.isdir(BACKEND):
    for name in sorted(os.listdir(BACKEND)):
        p = os.path.join(BACKEND, name)
        try:
            sz = os.path.getsize(p)
        except OSError:
            sz = -1
        print(f"  {name}  ({sz})", flush=True)

env = dict(os.environ)
env["PATH"] = (BACKEND + os.pathsep + VENDOR_BIN + os.pathsep
               + env.get("PATH", ""))

for exe_name in ("llama-server.exe", "llama-cli.exe"):
    exe = os.path.join(BACKEND, exe_name)
    print(f"\n=== {exe_name} --help (filtered) ===", flush=True)
    if not os.path.isfile(exe):
        print("  not present", flush=True)
        continue
    try:
        r = subprocess.run([exe, "--help"], capture_output=True,
                           text=True, timeout=60, env=env,
                           cwd=BACKEND)
        out = (r.stdout or "") + (r.stderr or "")
        print("  exit:", r.returncode, "chars:", len(out), flush=True)
        for line in out.splitlines()[:3]:
            print("  HEAD: " + line.rstrip(), flush=True)
        keys = ("moe", "override", "offload", "n-gpu", "cpu",
                "perf", "expert")
        for line in out.splitlines():
            low = line.lower()
            if any(k in low for k in keys):
                print("  " + line.rstrip(), flush=True)
    except Exception as e:
        print("  help failed:", repr(e), flush=True)

print("\nHELP DONE", flush=True)
