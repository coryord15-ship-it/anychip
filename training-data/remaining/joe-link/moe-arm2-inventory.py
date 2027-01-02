# moe-arm2-inventory.py -- Arm 2 step 1: inventory the PC for a
# standalone llama.cpp route + activation-logging flags.
# Plain job (system Python, no GPU work). ASCII only.
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

USER = r"~"
VENDOR_BIN = os.path.join(
    USER, ".lmstudio", "extensions", "backends", "vendor",
    "win-llama-rocm-vendor-v6", "bin")

print("=== vendor bin ===", flush=True)
print(VENDOR_BIN, "exists:", os.path.isdir(VENDOR_BIN), flush=True)
if os.path.isdir(VENDOR_BIN):
    for name in sorted(os.listdir(VENDOR_BIN)):
        p = os.path.join(VENDOR_BIN, name)
        try:
            sz = os.path.getsize(p)
        except OSError:
            sz = -1
        print(f"  {name}  ({sz} bytes)", flush=True)

print("\n=== other backend dirs ===", flush=True)
backends = os.path.join(USER, ".lmstudio", "extensions", "backends")
if os.path.isdir(backends):
    for root, dirs, files in os.walk(backends):
        depth = root[len(backends):].count(os.sep)
        if depth > 3:
            dirs[:] = []
            continue
        for f in files:
            if f.lower().endswith(".exe"):
                print("  exe:", os.path.join(root, f), flush=True)

print("\n=== llama exes elsewhere (bounded walk) ===", flush=True)
for base in (os.path.join(USER, ".lmstudio"), r"D:\YourProject",
             os.path.join(USER, "llama.cpp"), r"C:\llama.cpp"):
    if not os.path.isdir(base):
        continue
    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs
                   if d not in ("node_modules", ".git", "models")]
        if root[len(base):].count(os.sep) > 5:
            dirs[:] = []
            continue
        for f in files:
            low = f.lower()
            if low in ("llama-server.exe", "llama-cli.exe",
                       "llama-bench.exe"):
                if "backends" in root:
                    continue
                print("  found:", os.path.join(root, f), flush=True)

print("\n=== GGUF models ===", flush=True)
models_dir = os.path.join(USER, ".lmstudio", "models")
if os.path.isdir(models_dir):
    for root, dirs, files in os.walk(models_dir):
        for f in files:
            if f.lower().endswith(".gguf"):
                p = os.path.join(root, f)
                try:
                    sz = os.path.getsize(p) / 1e9
                except OSError:
                    sz = -1
                print(f"  {p}  ({sz:.2f} GB)", flush=True)

print("\n=== vendor llama-server --help: MoE / placement flags ===",
      flush=True)
server = os.path.join(VENDOR_BIN, "llama-server.exe")
if os.path.isfile(server):
    env = dict(os.environ)
    env["PATH"] = VENDOR_BIN + os.pathsep + env.get("PATH", "")
    try:
        r = subprocess.run([server, "--help"], capture_output=True,
                           text=True, timeout=60, env=env,
                           cwd=VENDOR_BIN)
        out = (r.stdout or "") + (r.stderr or "")
        print("help exit:", r.returncode, "chars:", len(out),
              flush=True)
        keys = ("moe", "cpu-moe", "override-tensor", "n-gpu",
                "offload", "cache")
        for line in out.splitlines():
            low = line.lower()
            if any(k in low for k in keys):
                print("  " + line.rstrip(), flush=True)
        # version line(s)
        for line in out.splitlines()[:4]:
            print("  HEAD: " + line.rstrip(), flush=True)
    except Exception as e:
        print("help failed:", repr(e), flush=True)
else:
    print("no llama-server.exe in vendor bin", flush=True)

print("\n=== libhipblas.dll locations under vendor tree ===",
      flush=True)
vendor_root = os.path.join(USER, ".lmstudio", "extensions",
                           "backends", "vendor")
for root, dirs, files in os.walk(vendor_root):
    for f in files:
        if f.lower() in ("libhipblas.dll", "rocblas.dll",
                         "amdhip64.dll"):
            print("  ", os.path.join(root, f), flush=True)

print("\nINVENTORY DONE", flush=True)
