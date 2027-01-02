# moe-arm2b-inventory.py -- Arm 2B step 0: inventory the fork
# download, find fork llama-server exes, capture fork --help
# (moe/perf lines), locate gpt-oss GGUF, check LM Studio
# state + free RAM. No GPU work. ASCII only.
import json
import os
import subprocess
import sys
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

USER = r"~"
WORK = r"D:\YourProject\moe-arm2"
FORK_DIR = os.path.join(WORK, "fork")
VENDOR_BIN = os.path.join(
    USER, ".lmstudio", "extensions", "backends", "vendor",
    "win-llama-rocm-vendor-v6", "bin")
LM = "http://127.0.0.1:1298"

print("=== fork tree ===", flush=True)
servers = []
for root, dirs, files in os.walk(FORK_DIR):
    for fn in sorted(files):
        p = os.path.join(root, fn)
        low = fn.lower()
        if low.endswith((".exe", ".dll", ".zip")):
            print(f"  {p} ({os.path.getsize(p)} B)", flush=True)
        if low == "llama-server.exe":
            servers.append(p)
print("fork llama-server exes:", servers, flush=True)

print("\n=== GGUF models ===", flush=True)
models_dir = os.path.join(USER, ".lmstudio", "models")
for root, dirs, files in os.walk(models_dir):
    for fn in sorted(files):
        if fn.lower().endswith(".gguf"):
            p = os.path.join(root, fn)
            print(f"  {p} ({os.path.getsize(p)/1e9:.2f} GB)",
                  flush=True)

print("\n=== fork --help (moe/perf lines) ===", flush=True)
env = dict(os.environ)
env["PATH"] = (VENDOR_BIN + os.pathsep + env.get("PATH", ""))
for srv in servers:
    print(f"--- {srv} ---", flush=True)
    try:
        r = subprocess.run([srv, "--help"], capture_output=True,
                           text=True, timeout=60, env=env,
                           cwd=os.path.dirname(srv))
        out = (r.stdout or "") + (r.stderr or "")
        print(f"  rc={r.returncode} help chars={len(out)}",
              flush=True)
        helpfile = os.path.join(
            WORK, "fork-help-" +
            os.path.basename(os.path.dirname(srv)) + ".txt")
        with open(helpfile, "w") as f:
            f.write(out)
        print("  help saved:", helpfile, flush=True)
        for line in out.splitlines():
            low = line.lower()
            if any(k in low for k in ("moe", "perf", "expert",
                                      "offload", "override",
                                      "cpu-moe", "ngl", "gpu")):
                print("   H:", line[:220], flush=True)
    except Exception as e:
        print("  help failed:", repr(e), flush=True)

print("\n=== LM Studio state ===", flush=True)
try:
    req = urllib.request.Request(LM + "/api/v0/models")
    with urllib.request.urlopen(req, timeout=15) as r:
        data = json.loads(r.read().decode())
    found = []

    def walk(node):
        if isinstance(node, dict):
            if node.get("state") == "loaded" and "id" in node:
                found.append(node["id"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(data)
    print("LM loaded:", found if found else "(none)", flush=True)
except Exception as e:
    print("LM check failed:", repr(e), flush=True)

print("\n=== RAM ===", flush=True)
try:
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-CimInstance Win32_OperatingSystem) | "
         "ForEach-Object { '{0:N1} GB free / {1:N1} GB total' "
         "-f ($_.FreePhysicalMemory/1MB), "
         "($_.TotalVisibleMemorySize/1MB) }"],
        capture_output=True, text=True, timeout=60)
    print(" ", (r.stdout or "").strip(), flush=True)
except Exception as e:
    print("RAM check failed:", repr(e), flush=True)

print("ARM2B INVENTORY DONE", flush=True)
