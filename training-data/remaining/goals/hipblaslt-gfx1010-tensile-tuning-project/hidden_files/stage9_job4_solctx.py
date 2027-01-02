import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job4.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
SOL = os.path.expanduser('~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/SolutionStructs/Solution.py')
emit("=== job1 head ===")
emit(run("head -n 25 ~/stage9_recon/job1.txt"))
emit("=== Solution.py 4040-4065 (StoreVectorWidth adjust) ===")
emit(run("sed -n '4040,4065p' " + SOL))
emit("=== Solution.py 8190-8250 (StoreRemap cluster) ===")
emit(run("sed -n '8190,8250p' " + SOL))
print("DONE_STAGE9_JOB4", flush=True)
