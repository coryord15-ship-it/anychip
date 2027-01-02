import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job28.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
TL = os.path.expanduser('~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite')
emit("=== overflowedResources assignments ===")
emit(run("grep -rn 'overflowedResources' " + TL + " --include='*.py' | grep -v Tests | head -25"))
emit("=== KernelWriter 11935-11960 ===")
emit(run("sed -n '11935,11960p' " + TL + "/KernelWriter.py"))
print("DONE_STAGE9_JOB28", flush=True)
