import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job6.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
SOL = os.path.expanduser('~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/SolutionStructs/Solution.py')
emit("=== Solution.py 6745-6772 (VALU SVW default branch) ===")
emit(run("sed -n '6745,6772p' " + SOL))
emit("=== Solution.py 6773-6850 (nativeStoreWidth / LSU gates) ===")
emit(run("sed -n '6773,6850p' " + SOL))
emit("=== enclosing def for 6737 block ===")
emit(run("awk 'NR<=6737 && /^  def |^def /{line=NR\": \"$0} END{}' " + SOL + "; grep -n '^  def \\|^def ' " + SOL + " | awk -F: '$1<6737' | tail -3"))
print("DONE_STAGE9_JOB6", flush=True)
