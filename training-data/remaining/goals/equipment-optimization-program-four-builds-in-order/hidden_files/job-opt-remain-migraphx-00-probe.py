import subprocess
SRC="~/joe-link/joe-link-linux.py"
src=open(SRC).read(); lines=src.splitlines()
print("SRC_LEN",len(src),"LINES",len(lines))
NEEDLES=["if key not in","tabOpt","pageOpt","OPTKEYS","OPTLABELS","shmemlat","migraphx","tabJobs","tabMon"]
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
print("=== phases ==="); print(run("ls -la ~/joe-link/opt-*-phases.json; echo ---SHMEMLAT---; head -c 400 ~/joe-link/opt-shmemlat-phases.json 2>/dev/null"))
print("=== ping ==="); print(run("curl -s http://127.0.0.1:8799/ping; echo"))
print("=== box recon ==="); print(run("ls ~/src/ 2>&1 | head -30; echo ---; ls /opt/rocm/lib/libmigraphx* 2>&1; ls /opt/rocm/include/migraphx* 2>&1 | head; python3 -c 'import migraphx; print(migraphx.__file__)' 2>&1 | head -3; echo ---tags---; git ls-remote --tags https://github.com/ROCm/AMDMIGraphX.git 2>&1 | grep -iE 'rocm-7.2|7.2' | head -20; echo ---branches---; git ls-remote --heads https://github.com/ROCm/AMDMIGraphX.git 2>&1 | grep -iE '7.2|release' | head -20"))
print("[done] probe")
import time; print("HOLD",flush=True); time.sleep(20)
