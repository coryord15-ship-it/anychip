import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job30.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
TL = os.path.expanduser('~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite')
emit("=== KernelWriter.py 265-345 (overflowedResources legend) ===")
emit(run("sed -n '265,345p' " + TL + "/KernelWriter.py"))
emit("=== assignments of code 3 ===")
emit(run("grep -rn 'overflowedResources = 3\\|overflowedResources=3\\|rejectKernel(3\\|rejectWithCode(3\\|, 3)' " + TL + " --include='*.py' | grep -v Tests | head -10"))
print("DONE_STAGE9_JOB30", flush=True)
