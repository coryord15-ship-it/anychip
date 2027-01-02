import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job2.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
emit("=== job1 head (baselines/git/locate) ===")
emit(run("head -n 40 ~/stage9_recon/job1.txt"))
emit("=== census: non-test source files ===")
emit(run("grep -v '/Tests/' ~/stage9_recon/sourceswap_census.txt | grep -v 'test_' | wc -l"))
emit(run("grep -v '/Tests/' ~/stage9_recon/sourceswap_census.txt | grep -v 'test_'"))
print("DONE_STAGE9_JOB2", flush=True)
