import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job16.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
TL = os.path.expanduser('~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite')
emit("=== SVC VALU part 2 (125-202) ===")
emit(run("sed -n '125,202p' " + TL + "/Components/ShiftVectorComponents.py"))
emit("=== sibling VALU component kernel dicts ===")
emit(run("sed -n '28,40p' " + TL + "/Components/NotLocalFullTileElements.py; sed -n '114,125p' " + TL + "/Components/LraTileAssignment.py; grep -n 'kernel = ' " + TL + "/Components/MAC_F16_HPA.py"))
emit("=== Component.py: ComputeStoreVgprs base + find/matches ===")
emit(run("grep -n 'class ComputeStoreVgprs\\|def find\\|def matches\\|class Component' " + TL + "/Component.py"))
print("DONE_STAGE9_JOB16", flush=True)
