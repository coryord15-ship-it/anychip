import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job27.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
TL = os.path.expanduser('~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite')
emit("=== 'Generating kernel source' producer ===")
emit(run("grep -rn 'Generating kernel source' " + TL + " --include='*.py' | grep -v Tests | head -5"))
emit("=== error code enum ===")
emit(run("grep -rn 'class.*Error\\|KERNEL_ERROR\\|ErrorCodes\\|= 3.*#\\|ERR_' " + TL + "/tensilelite/KernelWriter.py | head -10; grep -rn 'errorCode' " + TL + "/tensilelite/KernelWriter.py | head -20"))
print("DONE_STAGE9_JOB27", flush=True)
