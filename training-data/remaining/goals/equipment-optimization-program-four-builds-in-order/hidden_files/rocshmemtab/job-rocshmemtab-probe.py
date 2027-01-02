import subprocess, json
SRC = "~/joe-link/joe-link-linux.py"
src = open(SRC).read()
lines = src.splitlines()
print("SRC_LEN", len(src), "LINES", len(lines))
NEEDLES = ["if key not in", "tabOpt", "pageOpt", "OPTKEYS", "OPTLABELS", "hipdnn", "rocshmem", "tabJobs", "tabMon"]
seen=set()
for i,l in enumerate(lines):
    for n in NEEDLES:
        if n in l and (i,n) not in seen:
            seen.add((i,n)); print(f"LINE {i}: {l[:600]}")
for i,l in enumerate(lines):
    if 'id="tabOptPlan"' in l or 'id="tabJobs"' in l: print(f"TABBAR {i}: {l[:2000]}")
for i,l in enumerate(lines):
    if "function show(" in l:
        for j in range(i, min(i+50, len(lines))): print(f"SHOW {j}: {lines[j][:500]}")
        break
def run(cmd):
    r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
    return (r.stdout+r.stderr).strip()
print("=== box phases files ===")
print(run("ls -la ~/joe-link/opt-*-phases.json; echo ---HIPDNN---; cat ~/joe-link/opt-hipdnn-phases.json 2>/dev/null | head -c 600"))
print("=== ping ===")
print(run("curl -s http://127.0.0.1:8799/ping; echo"))
print("=== rocm / mpi / ib ===")
print(run("ls /opt/rocm/lib/librocshmem* 2>&1; ls -d /opt/rocm/include/rocshmem* 2>&1; ls ~/src/ 2>/dev/null; which mpicc mpirun ibv_devices 2>&1; dpkg -l 2>/dev/null | grep -iE 'openmpi|mpich|libibverbs|rdma' | head -20; ls /usr/include/infiniband 2>&1 | head -5"))
print("[done] rocshmemtab-probe")
import time; print("PROBE_CAPTURE_HOLD", flush=True); time.sleep(20)
