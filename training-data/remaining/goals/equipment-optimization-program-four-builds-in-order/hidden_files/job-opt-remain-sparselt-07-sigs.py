import subprocess, os
try: os.nice(10)
except: pass
def run(c,t=600):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t,executable="/bin/bash"); return (r.stdout+r.stderr)
def out(s=""): print(s,flush=True)
H="/opt/rocm/include/hipsparselt/hipsparselt.h"
out("SIGS:\n"+run(f"grep -n -A 14 'hipsparseLtStructuredDescriptorInit\\|hipsparseLtDenseDescriptorInit\\|hipsparseLtSpMMAPruneCheck\\|hipsparseLtSpMMAPrune(\\|hipsparseLtMatmulSearch' {H} | head -150"))
out("ARCHCOUNT: "+run("ls /opt/rocm/lib/hipsparselt/library/ | grep -oE 'gfx[0-9]+' | sort | uniq -c; ls /opt/rocm/lib/hipsparselt/library/ | wc -l"))
out("WATCH: "+run("curl -s http://127.0.0.1:8799/watch | grep -o 'SPARSELT DIAG\\|ROCSHMEM\\|tabOptSparselt\\|tabOptRocshmem' | sort | uniq -c; curl -s 'http://127.0.0.1:8799/opt/sparselt' | head -c 300; echo; tail -5 ~/joe-link/restart-waiter.log"))
out("[done] sigs")
import time; time.sleep(15)
