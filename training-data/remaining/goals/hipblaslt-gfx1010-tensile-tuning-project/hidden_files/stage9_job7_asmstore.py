import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job7.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
TL = os.path.expanduser('~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite')
emit("=== census lines: AsmStoreState/KernelWriter/Contractions/BenchmarkProblems ===")
emit(run("grep -E 'AsmStoreState\\.py|/KernelWriter\\.py|Contractions\\.py|BenchmarkProblems\\.py' ~/stage9_recon/sourceswap_census.txt"))
emit("=== AsmStoreState contexts ===")
emit(run("for ln in $(grep 'AsmStoreState.py' ~/stage9_recon/sourceswap_census.txt | awk -F: '{print $2}'); do a=$((ln-5)); b=$((ln+5)); echo \"--- around $ln ---\"; sed -n \"${a},${b}p\" " + TL + "/AsmStoreState.py; done"))
print("DONE_STAGE9_JOB7", flush=True)
