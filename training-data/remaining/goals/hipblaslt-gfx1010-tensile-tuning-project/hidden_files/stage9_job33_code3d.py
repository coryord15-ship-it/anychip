import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job33.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
TL = os.path.expanduser('~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite')
emit("=== GSU.py 985-1025 ===")
emit(run("sed -n '985,1025p' " + TL + "/Components/GSU.py"))
emit("=== KWA 22570-22600 ===")
emit(run("sed -n '22570,22600p' " + TL + "/KernelWriterAssembly.py"))
print("DONE_STAGE9_JOB33", flush=True)
