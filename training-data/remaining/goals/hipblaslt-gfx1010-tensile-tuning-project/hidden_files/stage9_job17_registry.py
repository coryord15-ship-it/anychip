import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job17.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
TL = os.path.expanduser('~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite')
emit("=== Component.py 113-200 (meta/matches/find) ===")
emit(run("sed -n '113,200p' " + TL + "/Component.py"))
emit("=== Component.py 270-300 (ComputeStoreVgprs base) ===")
emit(run("sed -n '270,300p' " + TL + "/Component.py"))
emit("=== references to ComputeStoreVgprsVALU / registration ===")
emit(run("grep -rn 'ComputeStoreVgprs' " + TL + "/Components/__init__.py " + TL + "/Component.py | head; grep -n '^class ' " + TL + "/Components/ComputeStoreVgprs.py; grep -rln 'ComputeStoreVgprsVALU' ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite --include='*.py' | grep -v Tests"))
print("DONE_STAGE9_JOB17", flush=True)
