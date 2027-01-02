import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job32.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
TL = os.path.expanduser('~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite')
emit("=== setOverflowedResources call sites ===")
emit(run("grep -rn 'setOverflowedResources' " + TL + " --include='*.py' | grep -v Tests | grep -v 'def setOverflowedResources'"))
print("DONE_STAGE9_JOB32", flush=True)
