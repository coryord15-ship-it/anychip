import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=1200):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage3/jobe_f64iso.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
emit("=== build f64-only probe ===")
emit(run("cd ~/stage3/probe && sed '/{\"f32\"/d' probe.cpp > probe_f64.cpp && /opt/rocm-7.2.4/bin/hipcc -O2 -I$HOME/hipblaslt-gfx1010-install/include probe_f64.cpp -o probe_f64 -L$HOME/hipblaslt-gfx1010-install/lib -lhipblaslt -Wl,-rpath,$HOME/hipblaslt-gfx1010-install/lib:/opt/rocm-7.2.4/lib 2>&1 | grep -c warning; ls -la probe_f64", timeout=900))
emit("=== run f64-only probe (fresh process) ===")
emit(run("cd ~/stage3/probe && LD_LIBRARY_PATH=$HOME/hipblaslt-gfx1010-install/lib:/opt/rocm-7.2.4/lib ./probe_f64 2>&1", timeout=1200))
emit("=== hipblaslt-bench f64 NT 256x64x32 smoke ===")
emit(run("cd ~/stage3/probe && HIP_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=$HOME/hipblaslt-gfx1010-install/lib:/opt/rocm-7.2.4/lib $HOME/hipblaslt-gfx1010-install/bin/hipblaslt-bench --help 2>&1 | grep -iE 'transpose|a_type|verify|--m,|-m ' | head -n 20", timeout=300))
emit("=== VRAM after ===")
emit(run("/opt/rocm-7.2.4/bin/rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[[0-9]\\].*Used'"))
print("DONE_STAGE3_JOBE", flush=True)
