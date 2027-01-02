import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=1200):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage3/jobf_f64algos.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
emit("=== patch probe_f64: algo index from env, single-case mode ===")
patch = '''
import re
src = open("~/stage3/probe/probe_f64.cpp").read()
src = src.replace("size_t wsSize = results[0].workspaceSize;",
 "int aidx = getenv(\"ALGO_IDX\") ? atoi(getenv(\"ALGO_IDX\")) : 0; if(aidx >= nAlgo) aidx = nAlgo-1;\n    size_t wsSize = results[aidx].workspaceSize;")
src = src.replace("&results[0].algo", "&results[aidx].algo")
src = src.replace("printf(\"RESULT %s %c%c M=%d N=%d K=%d maxAbsErr=",
 "printf(\"ALGOIDX=%d \", aidx); printf(\"RESULT %s %c%c M=%d N=%d K=%d maxAbsErr=")
open("~/stage3/probe/probe_f64.cpp","w").write(src)
print("patched")
'''
emit(run("python3 - <<'PYEOF'\n" + patch + "PYEOF"))
emit(run("cd ~/stage3/probe && /opt/rocm-7.2.4/bin/hipcc -O2 -I$HOME/hipblaslt-gfx1010-install/include probe_f64.cpp -o probe_f64 -L$HOME/hipblaslt-gfx1010-install/lib -lhipblaslt -Wl,-rpath,$HOME/hipblaslt-gfx1010-install/lib:/opt/rocm-7.2.4/lib 2>&1 | grep -c 'error'; ls -la probe_f64", timeout=900))
# probe_f64 main runs all f64 cases; first case is 256x64x32 NT. A crash kills the process,
# so run once per ALGO_IDX and read the first RESULT/crash.
for idx in range(4):
    emit(f"=== ALGO_IDX={idx} (fresh process) ===")
    emit(run(f"cd ~/stage3/probe && ALGO_IDX={idx} LD_LIBRARY_PATH=$HOME/hipblaslt-gfx1010-install/lib:/opt/rocm-7.2.4/lib ./probe_f64 2>&1 | head -n 8", timeout=600))
emit("=== VRAM after ===")
emit(run("/opt/rocm-7.2.4/bin/rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[[0-9]\\].*Used'"))
print("DONE_STAGE3_JOBF", flush=True)
