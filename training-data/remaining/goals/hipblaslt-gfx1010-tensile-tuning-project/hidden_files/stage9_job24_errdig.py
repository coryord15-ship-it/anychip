import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job24.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
emit("=== log size + first error context ===")
emit(run("wc -l ~/stage9-proof/createlib.log; grep -n 'Error\\|ERROR\\|Traceback\\|error 3\\|Exception' ~/stage9-proof/createlib.log | head -20"))
emit("=== first traceback block ===")
emit(run("awk '/Traceback/{found=NR} found && NR>=found && NR<=found+30' ~/stage9-proof/createlib.log | head -40"))
print("DONE_STAGE9_JOB24", flush=True)
