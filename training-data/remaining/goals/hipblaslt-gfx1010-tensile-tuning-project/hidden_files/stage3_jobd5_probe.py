import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=1500):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage3/jobd5_probe.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
emit(run("cd ~/stage3/probe && sed -i 's/HIPBLASLT_MATMUL_PERF_MAX_WORKSPACE_BYTES/HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES/' probe.cpp && grep -n 'PREF_MAX_WORKSPACE' probe.cpp"))
emit("=== compile probe ===")
emit(run("cd ~/stage3/probe && /opt/rocm-7.2.4/bin/hipcc -O2 -I$HOME/hipblaslt-gfx1010-install/include probe.cpp -o probe -L$HOME/hipblaslt-gfx1010-install/lib -lhipblaslt -Wl,-rpath,$HOME/hipblaslt-gfx1010-install/lib:/opt/rocm-7.2.4/lib 2>&1 | grep -E 'error|Error' | head; ls -la probe 2>/dev/null", timeout=900))
emit("=== enum devices ===")
emit(run("cd ~/stage3/probe && LD_LIBRARY_PATH=$HOME/hipblaslt-gfx1010-install/lib:/opt/rocm-7.2.4/lib ./probe enum", timeout=300))
emit("=== VRAM before ===")
emit(run("/opt/rocm-7.2.4/bin/rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[[0-9]\\].*Used'"))
emit("=== run probe cases ===")
emit(run("cd ~/stage3/probe && LD_LIBRARY_PATH=$HOME/hipblaslt-gfx1010-install/lib:/opt/rocm-7.2.4/lib ./probe 2>&1", timeout=1500))
emit("=== VRAM after ===")
emit(run("/opt/rocm-7.2.4/bin/rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[[0-9]\\].*Used'"))
print("DONE_STAGE3_JOBD5", flush=True)
