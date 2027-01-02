import subprocess, os
try: os.nice(10)
except: pass
def run(c,t=300):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t,executable="/bin/bash"); return (r.stdout+r.stderr)
def out(s=""): print(s,flush=True)
H="/opt/rocm/include/hipsparselt/hipsparselt.h"
out("FUNCS: "+run(f"grep -oE 'hipsparselt[A-Za-z]+' {H} | sort -u | tr '\\n' ' '")[:3000])
out("\nREADME190-235:\n"+run("sed -n '185,240p' ~/src/rocm-libraries/projects/hipsparselt/README.md"))
out("CMAKE100-145:\n"+run("sed -n '95,150p' ~/src/rocm-libraries/projects/hipsparselt/CMakeLists.txt"))
EX="~/src/rocm-libraries/projects/hipsparselt/clients/samples/example_spmm_strided_batched.cpp"
out("EX grep:\n"+run(f"grep -n 'Prune\\|prune\\|Sparse\\|sparse\\|MatmulAlgo\\|GetAlgByIdx\\|Initialize\\|m =\\|n =\\|k =\\|128\\|HIP_R_\\|COMPUTE_\\|row.*col.*multiple\\|multiple of' {EX} | head -80"))
out("[done] recon3")
import time; time.sleep(15)
