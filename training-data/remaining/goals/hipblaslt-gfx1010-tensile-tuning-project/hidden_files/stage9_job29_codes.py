import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job29.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
TL = os.path.expanduser('~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite')
emit("=== KWA 220-250 (code legend) ===")
emit(run("sed -n '220,250p' " + TL + "/KernelWriterAssembly.py"))
emit("=== KWA 3040-3110 (judgeRegisterBudget) ===")
emit(run("sed -n '3040,3110p' " + TL + "/KernelWriterAssembly.py"))
print("DONE_STAGE9_JOB29", flush=True)
