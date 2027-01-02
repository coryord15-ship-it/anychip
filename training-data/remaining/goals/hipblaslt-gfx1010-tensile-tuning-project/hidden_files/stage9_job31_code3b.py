import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job31.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
TL = os.path.expanduser('~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite')
emit("=== KernelWriter.py 11882-11935 (rejection reason printer) ===")
emit(run("sed -n '11882,11935p' " + TL + "/KernelWriter.py"))
print("DONE_STAGE9_JOB31", flush=True)
