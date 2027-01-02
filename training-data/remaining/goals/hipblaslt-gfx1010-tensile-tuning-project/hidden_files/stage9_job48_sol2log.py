import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job48.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
emit("=== createlib-sol2 log tail ===")
emit(run("tail -n 30 ~/stage9-proof/createlib-sol2.log | cut -c1-250"))
print("DONE_STAGE9_JOB48", flush=True)
