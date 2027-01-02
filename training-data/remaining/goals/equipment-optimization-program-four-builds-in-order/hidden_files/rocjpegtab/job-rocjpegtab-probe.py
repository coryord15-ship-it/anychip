import subprocess, os, json

SRC = "~/joe-link/joe-link-linux.py"
src = open(SRC).read()
lines = src.splitlines()
print("SRC_LEN", len(src), "LINES", len(lines))

NEEDLES = ["if key not in", 'tag = "opt-"', 'tag = "opt-htdiag"',
           "tabOptHiptensor", "pageOptHiptensor", "OPTKEYS=", "OPTLABELS=",
           "tabJobs", "tabMon", "show('opt", "show('jobs", "show('mon"]
seen = set()
for i, l in enumerate(lines):
    for n in NEEDLES:
        if n in l and (i, n) not in seen:
            seen.add((i, n))
            print(f"LINE {i}: {l[:400]}")

# full tab-bar line and the show() block
for i, l in enumerate(lines):
    if 'id="tabOptPlan"' in l:
        print("TABBAR_FULL", l[:1200])
for i, l in enumerate(lines):
    if "function show(" in l:
        for j in range(i, min(i + 30, len(lines))):
            print(f"SHOW {j}: {lines[j][:300]}")
        break

def run(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
    return (r.stdout + r.stderr).strip()

print("=== RECON: pinned tree projects ===")
print(run("ls ~/src/rocm-libraries/projects/ 2>/dev/null | sort | tr '\\n' ' '"))
print("=== RECON: jpeg/decode in projects ===")
print(run("ls ~/src/rocm-libraries/projects/ 2>/dev/null | grep -i -E 'jpeg|decode|video' ; echo rc=$?"))
print("=== RECON: ~/src top level ===")
print(run("ls ~/src/ 2>/dev/null | sort | tr '\\n' ' '"))
print("=== RECON: /opt/rocm presence ===")
print(run("find /opt/rocm -iname '*rocjpeg*' -o -iname '*rocdecode*' 2>/dev/null | head; echo find_done"))
print(run("ls /opt/rocm/include/ 2>/dev/null | grep -i -E 'jpeg|decode'; echo rc=$?"))
print(run("ls /opt/rocm/lib/ 2>/dev/null | grep -i -E 'jpeg|decode'; echo rc=$?"))
print("=== RECON: box-wide source search (home, depth-limited) ===")
print(run("find ~ -maxdepth 4 -iname '*rocjpeg*' -o -maxdepth 4 -iname '*rocdecode*' 2>/dev/null | grep -v joe-link | head -20; echo search_done"))
print("=== existing box phases files ===")
print(run("ls -la ~/joe-link/opt-*-phases.json"))
print("[done] rocjpegtab-probe")
import time; print("PROBE_CAPTURE_HOLD", flush=True); time.sleep(20)
