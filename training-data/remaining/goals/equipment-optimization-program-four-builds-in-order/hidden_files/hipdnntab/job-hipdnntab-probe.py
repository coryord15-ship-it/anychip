import subprocess, os, json
SRC = "~/joe-link/joe-link-linux.py"
src = open(SRC).read()
lines = src.splitlines()
print("SRC_LEN", len(src), "LINES", len(lines))
NEEDLES = ["if key not in", "tabOptRocjpeg", "pageOptRocjpeg", "tabOptHiptensor", "pageOptHiptensor", "OPTKEYS=", "OPTLABELS=", "tabJobs", "tabMon", "hipdnn", "rocjpeg"]
seen=set()
for i,l in enumerate(lines):
    for n in NEEDLES:
        if n in l and (i,n) not in seen:
            seen.add((i,n)); print(f"LINE {i}: {l[:500]}")
for i,l in enumerate(lines):
    if 'id="tabOptPlan"' in l: print("TABBAR_FULL", l[:1500])
for i,l in enumerate(lines):
    if "function show(" in l:
        for j in range(i, min(i+40, len(lines))): print(f"SHOW {j}: {lines[j][:400]}")
        break
def run(cmd):
    r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
    return (r.stdout+r.stderr).strip()
print("=== existing box phases files ===")
print(run("ls -la ~/joe-link/opt-*-phases.json; echo ---; cat ~/joe-link/opt-rocjpeg-phases.json 2>/dev/null | head -c 400"))
print("=== ping ===")
print(run("curl -s http://127.0.0.1:8799/ping; echo"))
print("[done] hipdnntab-probe")
import time; print("PROBE_CAPTURE_HOLD", flush=True); time.sleep(20)
