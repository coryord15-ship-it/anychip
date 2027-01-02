import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=1700):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job56.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
emit(run("/opt/rocm/bin/rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[[0-9]\\].*Used' | head -3"))
emit("=== run probe on 5700 XT ===")
emit(run("cd ~/stage9-proof && timeout 1500 ./probe_fp16 > ~/stage9-proof/probe_out.txt 2>&1; echo PROBE_EXIT=$?; cat ~/stage9-proof/probe_out.txt", timeout=1600))
print("DONE_STAGE9_JOB56", flush=True)
