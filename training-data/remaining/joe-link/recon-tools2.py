# recon-tools2.py -- find llama-bench / llama-perplexity on
# the PC (fork folder, other backends, scoped search).
# Read-only. ASCII only.
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

USER = r"~"

print("=== all LM Studio backends ===", flush=True)
bdir = os.path.join(USER, ".lmstudio", "extensions", "backends")
try:
    for name in sorted(os.listdir(bdir)):
        print("  backend:", name, flush=True)
        sub = os.path.join(bdir, name)
        if os.path.isdir(sub):
            exes = [f for f in os.listdir(sub)
                    if f.endswith(".exe")]
            print("    exes:", exes, flush=True)
except Exception as e:
    print("  ERR", repr(e), flush=True)

print("\n=== fork folder inventory ===", flush=True)
fork = r"D:\YourProject\moe-arm2\fork"
for root, dirs, files in os.walk(fork):
    depth = root[len(fork):].count(os.sep)
    if depth > 3:
        dirs[:] = []
        continue
    for f in sorted(files):
        p = os.path.join(root, f)
        try:
            sz = os.path.getsize(p)
        except OSError:
            sz = -1
        print(f"  {p}  {sz}", flush=True)

print("\n=== scoped search: llama-bench/perplexity/cli ===",
      flush=True)
roots = [r"D:\YourProject", os.path.join(USER, ".lmstudio"),
         r"C:\llama.cpp", r"C:\tools"]
targets = ("llama-bench.exe", "llama-perplexity.exe",
           "llama-cli.exe", "llama-server.exe")
for root in roots:
    if not os.path.isdir(root):
        continue
    for r2, dirs, files in os.walk(root):
        # keep it shallow-ish and skip huge model dirs
        if "models" in r2.split(os.sep):
            dirs[:] = []
            continue
        for f in files:
            if f.lower() in targets:
                print("  FOUND", os.path.join(r2, f), flush=True)

print("\n=== GPU perf counters sanity ===", flush=True)
try:
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-Counter '\\GPU Adapter Memory(*)\\Dedicated "
         "Usage').CounterSamples | ForEach-Object { "
         "$_.InstanceName + ' ' + [math]::Round($_.CookedValue"
         "/1MB,1).ToString() + ' MB' }"],
        capture_output=True, text=True, timeout=60)
    print((r.stdout or "").strip() or "(no output)", flush=True)
    if r.stderr:
        print("  STDERR:", r.stderr.strip()[:300], flush=True)
except Exception as e:
    print("  ERR", repr(e), flush=True)

print("RECON2 DONE", flush=True)
