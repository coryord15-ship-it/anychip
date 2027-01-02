# lm-serverlog.py -- tail LM Studio's server-logs (the right
# folder this time) for the failed 30B load's real error.
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

for sub in ("server-logs", "dev-logs"):
    d = os.path.join(r"~\.lmstudio", sub)
    print(f"=== {sub} ===", flush=True)
    files = []
    if os.path.isdir(d):
        for dirpath, _dn, fn in os.walk(d):
            for name in fn:
                p = os.path.join(dirpath, name)
                try:
                    files.append((os.path.getmtime(p), p,
                                  os.path.getsize(p)))
                except OSError:
                    pass
    files.sort(reverse=True)
    for mt, p, sz in files[:5]:
        print(f"   {time.strftime('%H:%M:%S', time.localtime(mt))} "
              f"{sz} bytes  {p}", flush=True)
    if files:
        _mt, p, _sz = files[0]
        print(f"--- tail of newest: {os.path.basename(p)} ---",
              flush=True)
        try:
            with open(p, "rb") as f:
                data = f.read()
            text = data.decode("utf-8", "replace")
            lines = text.splitlines()
            keys = ("error", "fail", "qwen3", "30b", "context",
                    "alloc", "memory", "rocm", "hip", "kernel",
                    "backend", "exit", "load", "vram", "gpu")
            hits = [ln for ln in lines
                    if any(k in ln.lower() for k in keys)]
            for ln in hits[-50:]:
                print("   " + ln[:320], flush=True)
            if not hits:
                for ln in lines[-15:]:
                    print("   " + ln[:320], flush=True)
        except OSError as e:
            print(f"   <{e}>", flush=True)
    print(flush=True)
print("SERVERLOG DONE", flush=True)
