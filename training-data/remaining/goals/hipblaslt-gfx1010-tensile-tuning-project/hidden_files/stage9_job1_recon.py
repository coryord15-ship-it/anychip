import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=1200):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
os.makedirs(os.path.expanduser('~/stage9_recon'), exist_ok=True)
LOG = os.path.expanduser('~/stage9_recon/job1.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
emit("=== baselines ===")
emit(run("/opt/rocm-7.2.4/bin/rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[[0-9]\\].*Used'"))
emit(run("ps aux | grep -E 'llama|ggml' | grep -v grep | head -5; echo ---"))
emit("=== git state ===")
emit(run("cd ~/src/rocm-libraries && git status --porcelain | head -5; echo PRISTINE_END; git rev-parse --short HEAD"))
emit(run("cd ~/src/rocm-libraries-1010lt && git status --porcelain; echo WT_END; git rev-parse --short HEAD"))
emit("=== locate tensilelite ===")
emit(run("ls ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/Tensile/Components/ComputeStoreVgprs.py ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/Tensile/Solution.py ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/Tensile/KernelWriterAssembly.py 2>&1"))
TL = "src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite"
emit("=== SourceSwap census (full -> ~/stage9_recon/sourceswap_census.txt) ===")
emit(run("cd ~ && grep -rn 'SourceSwap' " + TL + " --include='*.py' > ~/stage9_recon/sourceswap_census.txt; wc -l ~/stage9_recon/sourceswap_census.txt; grep -c 'SourceSwap' ~/stage9_recon/sourceswap_census.txt"))
emit(run("cd ~ && grep -rn 'SourceSwap' " + TL + " --include='*.py' | awk -F: '{print $1}' | sort | uniq -c | sort -rn"))
print("DONE_STAGE9_JOB1", flush=True)
