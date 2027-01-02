import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job26.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
TL = os.path.expanduser('~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite')
emit("=== where 'resulted in error' is produced ===")
emit(run("grep -rn 'resulted in error' " + TL + " --include='*.py' | head -5"))
emit("=== generateKernelSource / error code source ===")
emit(run("grep -rn 'def generateKernelSource\\|ErrorCode\\|errorCode == 3\\|return 3' " + TL + "/tensilelite/TensileCreateLibrary.py " + TL + "/tensilelite/KernelWriter.py 2>/dev/null | head -15"))
emit("=== lib-out2 generated files ===")
emit(run("find ~/stage9-proof/lib-out2 -name '*.s' -o -name '*.o' -o -name '*.log' -o -name '*.txt' | head -30; ls ~/stage9-proof/lib-out2/library/gfx1010/ 2>/dev/null"))
print("DONE_STAGE9_JOB26", flush=True)
