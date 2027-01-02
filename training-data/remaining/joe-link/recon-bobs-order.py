# recon-bobs-order.py -- inventory for the settings-diff +
# Q3 full-GPU jobs: backend tools, server logs, disk space,
# model folders, GPU tooling. Read-only. ASCII only.
import os
import shutil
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
MODELS = os.path.join(USER, ".lmstudio", "models")

print("=== backend dir ===", flush=True)
try:
    for name in sorted(os.listdir(BACKEND)):
        p = os.path.join(BACKEND, name)
        if os.path.isfile(p):
            print(f"  {name}  {os.path.getsize(p)}", flush=True)
except Exception as e:
    print("  ERR", repr(e), flush=True)

print("\n=== llama-server --version ===", flush=True)
env = dict(os.environ)
env["PATH"] = (BACKEND + os.pathsep + VENDOR_BIN + os.pathsep
               + env.get("PATH", ""))
try:
    r = subprocess.run(
        [os.path.join(BACKEND, "llama-server.exe"), "--version"],
        capture_output=True, text=True, timeout=60, env=env,
        cwd=BACKEND)
    print((r.stdout or "") + (r.stderr or ""), flush=True)
except Exception as e:
    print("  ERR", repr(e), flush=True)

print("\n=== vendor bin (rocm-smi?) ===", flush=True)
try:
    names = sorted(os.listdir(VENDOR_BIN))
    hits = [n for n in names if "smi" in n.lower()
            or "hip" in n.lower()][:20]
    print("  smi/hip entries:", hits, flush=True)
    print("  total files:", len(names), flush=True)
except Exception as e:
    print("  ERR", repr(e), flush=True)

print("\n=== server logs ===", flush=True)
logroot = os.path.join(USER, ".lmstudio", "server-logs")
for root, dirs, files in os.walk(logroot):
    for f in sorted(files):
        p = os.path.join(root, f)
        print(f"  {p}  {os.path.getsize(p)}  "
              f"mtime {os.path.getmtime(p):.0f}", flush=True)

print("\n=== disk free ===", flush=True)
for drive in ("C:\\", "D:\\"):
    try:
        u = shutil.disk_usage(drive)
        print(f"  {drive} total {u.total/2**30:.1f} GB "
              f"free {u.free/2**30:.1f} GB", flush=True)
    except Exception as e:
        print(f"  {drive} ERR", repr(e), flush=True)

print("\n=== models tree (2 levels) ===", flush=True)
try:
    for a in sorted(os.listdir(MODELS)):
        pa = os.path.join(MODELS, a)
        if os.path.isdir(pa):
            for b in sorted(os.listdir(pa)):
                pb = os.path.join(pa, b)
                if os.path.isdir(pb):
                    for c in sorted(os.listdir(pb)):
                        pc = os.path.join(pb, c)
                        sz = (os.path.getsize(pc)
                              if os.path.isfile(pc) else -1)
                        print(f"  {a}/{b}/{c}  {sz}", flush=True)
                else:
                    print(f"  {a}/{b} (file)", flush=True)
except Exception as e:
    print("  ERR", repr(e), flush=True)

print("\n=== curl.exe ===", flush=True)
print("  ", shutil.which("curl"), shutil.which("curl.exe"),
      flush=True)

print("\n=== GPU processes (nvidia-smi style check via PS) ===",
      flush=True)
try:
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "Get-Process | Where-Object { $_.ProcessName -match "
         "'llama|LM Studio|firecut|python' } | ForEach-Object "
         "{ $_.ProcessName + ' ' + $_.Id }"],
        capture_output=True, text=True, timeout=60)
    print((r.stdout or "").strip() or "(none)", flush=True)
except Exception as e:
    print("  ERR", repr(e), flush=True)

print("RECON DONE", flush=True)
