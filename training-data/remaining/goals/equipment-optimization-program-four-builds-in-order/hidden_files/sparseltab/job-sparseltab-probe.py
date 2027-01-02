import subprocess, json
SRC="~/joe-link/joe-link-linux.py"
src=open(SRC).read(); lines=src.splitlines()
print("SRC_LEN",len(src),"LINES",len(lines))
NEEDLES=["if key not in","tabOpt","pageOpt","OPTKEYS","OPTLABELS","rocshmem","sparselt","tabJobs","tabMon"]
for i,l in enumerate(lines):
    for n in NEEDLES:
        if n in l: print(f"LINE {i}: {l[:800]}"); break
for i,l in enumerate(lines):
    if 'id="tabOptPlan"' in l or 'id="tabJobs"' in l: print(f"TABBAR {i}: {l[:2500]}")
for i,l in enumerate(lines):
    if "function show(" in l:
        for j in range(i,min(i+60,len(lines))): print(f"SHOW {j}: {lines[j][:600]}")
        break
def run(c):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=120); return (r.stdout+r.stderr).strip()
print("=== phases ==="); print(run("ls -la ~/joe-link/opt-*-phases.json; echo ---ROCSHMEM---; cat ~/joe-link/opt-rocshmem-phases.json 2>/dev/null | head -c 800"))
print("=== ping ==="); print(run("curl -s http://127.0.0.1:8799/ping; echo"))
print("=== hipsparselt install ==="); print(run("ls -la /opt/rocm/include/hipsparselt* 2>&1; ls /opt/rocm/lib/libhipsparselt* 2>&1; ls ~/src/rocm-libraries/projects/hipsparselt/ 2>&1 | head -40"))
print("[done] probe")
import time; print("HOLD",flush=True); time.sleep(20)
