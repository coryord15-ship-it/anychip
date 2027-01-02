import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job5.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
SOL = os.path.expanduser('~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/SolutionStructs/Solution.py')
for a,b in [(3920,3935),(6496,6512),(6572,6588),(6643,6658),(6730,6745)]:
    emit("=== Solution.py %d-%d ===" % (a,b))
    emit(run("sed -n '%d,%dp' %s" % (a,b,SOL)))
print("DONE_STAGE9_JOB5", flush=True)
