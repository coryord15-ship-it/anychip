import subprocess, os
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def run(c,t=300):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t,executable="/bin/bash"); return r.returncode,(r.stdout+r.stderr)
def out(s=""): print(s,flush=True)
H="/opt/rocm/include/hipsparselt/hipsparselt.h"
out("HDR ls: "+run("ls /opt/rocm/include/hipsparselt/; wc -l /opt/rocm/include/hipsparselt/*.h")[1])
rc,o=run(f"grep -n 'hipsparselt[A-Za-z]*(' {H} | head -120"); out("=== API FUNCS ===\n"+o)
rc,o=run(f"grep -n -i 'sparsity\\|prune\\|2:4\\|structured\\|HIPSPARSELT_MATMUL' {H} | head -160"); out("=== SPARSITY/PRUNE/CONFIG ===\n"+o)
rc,o=run(f"grep -n 'typedef enum' -A 30 {H} | head -400"); out("=== ENUMS ===\n"+o[:9000])
EX="~/src/rocm-libraries/projects/hipsparselt/clients/samples/example_spmm_strided_batched.cpp"
out("EXAMPLE exists: "+run(f"ls -la {EX}; wc -l {EX}")[1])
rc,o=run(f"cat {EX}"); out("=== EXAMPLE FULL ===\n"+o[:14000])
out("[done] recon1")
import time; time.sleep(15)
