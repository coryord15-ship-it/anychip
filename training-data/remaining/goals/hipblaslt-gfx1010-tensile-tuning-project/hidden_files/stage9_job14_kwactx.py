import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job14.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
TL = os.path.expanduser('~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite')
emit("=== KWA 19405-19432 (notLocalSplitUGlobalWriteIndices calls) ===")
emit(run("sed -n '19405,19432p' " + TL + "/KernelWriterAssembly.py"))
emit("=== KWA 18970-18990 (other call site) ===")
emit(run("sed -n '18970,18990p' " + TL + "/KernelWriterAssembly.py"))
emit("=== KWA 17805-17830 (ShiftVectorComponents call) ===")
emit(run("sed -n '17805,17830p' " + TL + "/KernelWriterAssembly.py"))
emit("=== KWA 12130-12148 (ValuC comment) ===")
emit(run("sed -n '12130,12148p' " + TL + "/KernelWriterAssembly.py"))
print("DONE_STAGE9_JOB14", flush=True)
