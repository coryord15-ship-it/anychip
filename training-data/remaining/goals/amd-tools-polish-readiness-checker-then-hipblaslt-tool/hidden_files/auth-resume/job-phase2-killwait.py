#!/usr/bin/env python3
"""Kill the D-state llama-perplexity orphan (pid seen in procdiag) and
WAIT until it actually exits (D-state kills land when the pending IO
completes; the process holds 28.8 GB RSS until then). Poll ps every
20 s; report exit or still-present after ~25 min."""
import os, subprocess, time
os.nice(10)

def alive():
    r = subprocess.run("pgrep -fa llama-perplexity; pgrep -fa llama-cli",
                       shell=True, capture_output=True, text=True)
    return r.stdout.strip()

print("before:", alive() or "(none)", flush=True)
os.system("pkill -9 -f llama-perplexity; pkill -9 -f llama-cli; "
          "pkill -9 -f llama-bench")
t0 = time.time()
while time.time() - t0 < 1500:
    a = alive()
    if not a:
        print(f"all llama processes gone after "
              f"{time.time()-t0:.0f}s", flush=True)
        break
    print(f"[hb {time.strftime('%H:%M:%S')}] still alive "
          f"({int(time.time()-t0)}s): {a[:120]}", flush=True)
    time.sleep(20)
else:
    print("STILL ALIVE after 1500s:", alive(), flush=True)
r = subprocess.run("free -g | head -2; uptime", shell=True,
                   capture_output=True, text=True)
print(r.stdout)
print("=== done ===")
