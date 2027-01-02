import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job15.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
F = os.path.expanduser('~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/Components/ShiftVectorComponents.py')
emit("=== ShiftVectorComponents.py 39-125 (VALU class part 1) ===")
emit(run("sed -n '39,125p' " + F))
print("DONE_STAGE9_JOB15", flush=True)
