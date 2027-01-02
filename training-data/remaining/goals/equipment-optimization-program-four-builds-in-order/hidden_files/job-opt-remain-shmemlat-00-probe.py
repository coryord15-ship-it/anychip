import subprocess
SRC="~/joe-link/joe-link-linux.py"
src=open(SRC).read(); lines=src.splitlines()
print("SRC_LEN",len(src),"LINES",len(lines))
NEEDLES=["if key not in","tabOpt","pageOpt","OPTKEYS","OPTLABELS","sparselt","shmemlat","tabJobs","tabMon"]
for i,l in enumerate(lines):
    for n in NEEDLES:
        if n in l: print(f"LINE {i}: {l[:900]}"); break
for i,l in enumerate(lines):
    if 'id="tabOpt' in l or 'id="tabJobs"' in l: print(f"TABBAR {i}: {l[:3000]}")
for i,l in enumerate(lines):
    if "function show(" in l:
        for j in range(i,min(i+70,len(lines))): print(f"SHOW {j}: {lines[j][:700]}")
        break
def run(c):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=120); return (r.stdout+r.stderr).strip()
print("=== phases ==="); print(run("ls -la ~/joe-link/opt-*-phases.json; echo ---SPARSELT---; head -c 500 ~/joe-link/opt-sparselt-phases.json 2>/dev/null"))
print("=== ping ==="); print(run("curl -s http://127.0.0.1:8799/ping; echo"))
print("=== grade dir ==="); print(run("ls -la ~/rocshmem-grade/; ls ~/rocshmem-gfx1201-1010-install/lib/ ~/rocshmem-ro-install/lib/ 2>&1; /opt/rocm/bin/rocm-smi --showclocks --showmemclocks 2>&1 | head -40"))
print("[done] probe")
import time; print("HOLD",flush=True); time.sleep(20)
