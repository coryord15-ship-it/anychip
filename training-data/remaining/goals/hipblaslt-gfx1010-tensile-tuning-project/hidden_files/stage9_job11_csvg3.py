import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job11.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
F = os.path.expanduser('~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/Components/ComputeStoreVgprs.py')
emit("=== ComputeStoreVgprs.py 170-300 (MFMA body cont + MFMASwap head) ===")
emit(run("sed -n '170,300p' " + F))
print("DONE_STAGE9_JOB11", flush=True)
