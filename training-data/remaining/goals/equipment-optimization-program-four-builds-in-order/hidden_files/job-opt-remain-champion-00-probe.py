import subprocess
SRC="~/joe-link/joe-link-linux.py"
src=open(SRC).read(); lines=src.splitlines()
print("SRC_LEN",len(src),"LINES",len(lines))
NEEDLES=["if key not in","tabOpt","pageOpt","OPTKEYS","OPTLABELS","migraphx","champion","tabJobs","tabMon"]
for i,l in enumerate(lines):
    for n in NEEDLES:
        if n in l: print(f"LINE {i}: {l[:900]}"); break
for i,l in enumerate(lines):
    if 'id="tabOpt' in l or 'id="tabJobs"' in l: print(f"TABBAR {i}: {l[:3000]}")
for i,l in enumerate(lines):
    if "function show(" in l:
        for j in range(i,min(i+70,len(lines))): print(f"SHOW {j}: {lines[j][:700]}")
        break
def run(c,t=180):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
print("=== phases ==="); print(run("ls -la ~/joe-link/opt-*-phases.json"))
print("=== ping ==="); print(run("curl -s http://127.0.0.1:8799/ping; echo"))
print("=== llama builds ==="); print(run("ls ~/src/llama.cpp/ 2>&1 | head; echo ---BUILDS---; for d in ~/src/llama.cpp/build*/; do echo $d; ls $d/bin 2>/dev/null | grep -E 'llama-(bench|cli|completion|server)' ; done"))
print("=== mgr build detail ==="); print(run("ls -la ~/src/llama.cpp/build-hip-mgr/bin/ 2>&1 | head -30; cd ~/src/llama.cpp && git log --oneline -1 2>&1; git status --porcelain 2>&1 | head"))
print("=== model paths ==="); print(run("ls -la ~/q1/models/qwen4-35b-a3b/ 2>&1; echo ---WINC---; ls -la ~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/ 2>&1"))
print("=== perf tools ==="); print(run("which perf; perf --version 2>&1 | head -2; cat /proc/sys/kernel/perf_event_paranoid 2>&1; which gprofiler rocprof 2>&1; ls /opt/rocm/bin/rocprof* 2>&1 | head"))
print("=== bench help ==="); print(run("~/src/llama.cpp/build-hip-mgr/bin/llama-bench --help 2>&1 | head -80"))
print("=== cli help perf ==="); print(run("~/src/llama.cpp/build-hip-mgr/bin/llama-cli --help 2>&1 | grep -iE 'perf|n-cpu-moe|ctk|ctv|ngl' | head -20"))
print("=== procs/gpu ==="); print(run("pgrep -af llama | head; echo ---; rocm-smi --showproductname 2>&1 | head -20; echo ---; nproc; free -g | head -3"))
print("[done] probe")
import time; print("HOLD",flush=True); time.sleep(20)
