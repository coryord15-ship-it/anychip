import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job3.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
TL = os.path.expanduser('~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite')
emit("=== job1 head ===")
emit(run("head -n 30 ~/stage9_recon/job1.txt"))
emit("=== census: remaining key files ===")
emit(run("grep -E 'AsmStoreState|KernelWriter\\.py|Solution\\.py|Contractions|BenchmarkProblems|Utilities|SolutionStructs' ~/stage9_recon/sourceswap_census.txt"))
emit("=== KWA 13042 context ===")
emit(run("sed -n '13015,13060p' " + TL + "/KernelWriterAssembly.py"))
emit("=== Solution.py 1704 context ===")
emit(run("grep -n 'SourceSwap' " + TL + "/Solution.py"))
print("DONE_STAGE9_JOB3", flush=True)
