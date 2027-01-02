import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job13.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
TL = os.path.expanduser('~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite')
emit("=== all computeStoreVgprs mentions in KWA ===")
emit(run("grep -n 'computeStoreVgprs' " + TL + "/KernelWriterAssembly.py"))
emit("=== KWA wrapper (find def line, print it +25) ===")
emit(run("D=$(grep -n 'def computeStoreVgprs' " + TL + "/KernelWriterAssembly.py | head -1 | cut -d: -f1); echo def=$D; sed -n \"${D},$((D+28))p\" " + TL + "/KernelWriterAssembly.py"))
emit("=== ShiftVectorComponents.py classes + kernel dicts ===")
emit(run("grep -n '^class \\|kernel = ' " + TL + "/Components/ShiftVectorComponents.py; wc -l " + TL + "/Components/ShiftVectorComponents.py"))
print("DONE_STAGE9_JOB13", flush=True)
