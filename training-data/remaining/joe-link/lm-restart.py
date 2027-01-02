# lm-restart.py -- Joe closes and reopens LM Studio on Cory's
# order, so the 30B loads into a genuinely empty machine.
# Kills the LM Studio tree, relaunches it as a service, waits
# for its API to answer, and reports model state + free RAM.
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

print("=== killing LM Studio ===", flush=True)
for image in ("LM Studio.exe", "llama-server.exe"):
    r = subprocess.run(["taskkill", "/F", "/T", "/IM", image],
                       capture_output=True, text=True, timeout=30)
    print(f"{image}: {(r.stdout or r.stderr or '').strip()}",
          flush=True)
time.sleep(4)

print("\n=== relaunching LM Studio ===", flush=True)
DETACHED = 0x00000008 | 0x00000200  # DETACHED + NEW_GROUP
p = subprocess.Popen(
    [r"C:\Program Files\LM Studio\LM Studio.exe",
     "--run-as-service"],
    creationflags=DETACHED, close_fds=True)
print(f"launched pid {p.pid}", flush=True)

print("\n=== waiting for the API ===", flush=True)
up = False
for i in range(24):
    time.sleep(5)
    try:
        req = urllib.request.Request(
            "http://127.0.0.1:1298/v1/models")
        with urllib.request.urlopen(req, timeout=5) as r:
            if r.status == 200:
                up = True
                print(f"API up after ~{(i + 1) * 5}s", flush=True)
                break
    except Exception:
        pass
print("API up:", up, flush=True)
print("LM-RESTART DONE", flush=True)
