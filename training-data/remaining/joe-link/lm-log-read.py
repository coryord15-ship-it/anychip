# lm-log-read.py -- read LM Studio's own logs around the failed
# 30B load (19:20-19:22) and find any saved per-model load config
# for the 30B. Scoped to the .lmstudio folder.
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = r"~\.lmstudio"

print("=== .lmstudio top level ===", flush=True)
try:
    for e in sorted(os.listdir(ROOT)):
        print("   " + e, flush=True)
except OSError as e:
    print(f"<{e}>", flush=True)

logs_dir = os.path.join(ROOT, "logs")
print("\n=== log files (newest first) ===", flush=True)
files = []
if os.path.isdir(logs_dir):
    for dirpath, _dn, fn in os.walk(logs_dir):
        for name in fn:
            p = os.path.join(dirpath, name)
            try:
                files.append((os.path.getmtime(p), p,
                              os.path.getsize(p)))
            except OSError:
                pass
files.sort(reverse=True)
for mt, p, sz in files[:8]:
    print(f"   {time.strftime('%H:%M:%S', time.localtime(mt))} "
          f"{sz} bytes  {p}", flush=True)

KEYS = ("error", "fail", "qwen3-coder", "30b", "context", "kv",
        "alloc", "memory", "rocm", "hip", "kernel", "backend",
        "llama-server", "exit code", "load")
for _mt, p, _sz in files[:3]:
    print(f"\n=== interesting lines: {os.path.basename(p)} ===",
          flush=True)
    try:
        with open(p, "r", errors="replace") as f:
            lines = f.readlines()
        hits = [ln.rstrip() for ln in lines
                if any(k in ln.lower() for k in KEYS)]
        for ln in hits[-45:]:
            print("   " + ln[:300], flush=True)
        if not hits:
            print("   (no keyword lines; last 10 lines:)", flush=True)
            for ln in lines[-10:]:
                print("   " + ln.rstrip()[:300], flush=True)
    except OSError as e:
        print(f"   <{e}>", flush=True)

print("\n=== saved configs mentioning the 30B ===", flush=True)
count = 0
for dirpath, _dn, fn in os.walk(ROOT):
    if count > 6:
        break
    depth = dirpath[len(ROOT):].count(os.sep)
    if depth > 3:
        continue
    for name in fn:
        if not name.endswith((".json", ".yaml", ".yml")):
            continue
        p = os.path.join(dirpath, name)
        try:
            if os.path.getsize(p) > 300000:
                continue
            with open(p, "r", errors="replace") as f:
                data = f.read()
        except OSError:
            continue
        if "qwen3-coder-30b" in data:
            print(f"--- {p}", flush=True)
            i = data.find("qwen3-coder-30b")
            print(data[max(0, i - 200):i + 900], flush=True)
            count += 1
if count == 0:
    print("   (no saved config mentions the 30B)", flush=True)
print("\nLOGREAD DONE", flush=True)
