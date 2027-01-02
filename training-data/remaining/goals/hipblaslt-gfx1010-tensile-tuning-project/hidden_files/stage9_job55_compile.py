import subprocess, os
def run(cmd, timeout=1200):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job55.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
emit("=== full compile output ===")
emit(run("INST=$HOME/stage9-proof/install-proof; /opt/rocm-7.2.4/bin/hipcc -O2 -I$INST/include ~/stage9-proof/probe_fp16.cpp -o ~/stage9-proof/probe_fp16 -L$INST/lib -lhipblaslt -Wl,-rpath,$INST/lib > ~/stage9-proof/compile.log 2>&1; echo COMPILE_EXIT=$?; grep -E 'error|undefined' ~/stage9-proof/compile.log | head -8; ls -la ~/stage9-proof/probe_fp16 2>/dev/null"))
print("DONE_STAGE9_JOB55", flush=True)
