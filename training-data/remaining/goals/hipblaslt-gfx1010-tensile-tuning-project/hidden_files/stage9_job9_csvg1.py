import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job9.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
TL = os.path.expanduser('~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite')
emit("=== KWA: enclosing defs near 13837 and 13042 ===")
emit(run("grep -n '    def \\|  def ' " + TL + "/KernelWriterAssembly.py | awk -F: '$1<13837' | tail -2; grep -n '    def \\|  def ' " + TL + "/KernelWriterAssembly.py | awk -F: '$1<13042' | tail -2"))
emit("=== KWA 13825-13845 ===")
emit(run("sed -n '13825,13845p' " + TL + "/KernelWriterAssembly.py"))
emit("=== ShiftVectorComponents callers ===")
emit(run("grep -rn 'ShiftVectorComponents' " + TL + " --include='*.py' | grep -v '/Tests/' | grep -v 'Components/ShiftVectorComponents.py'"))
emit("=== ComputeStoreVgprs.py size + lines 1-60 ===")
emit(run("wc -l " + TL + "/Components/ComputeStoreVgprs.py; sed -n '1,60p' " + TL + "/Components/ComputeStoreVgprs.py"))
print("DONE_STAGE9_JOB9", flush=True)
