import subprocess, os
try: os.nice(10)
except: pass
def run(c,t=300):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t,executable="/bin/bash"); return (r.stdout+r.stderr)
def out(s=""): print(s,flush=True)
H="/opt/rocm/include/hipsparselt/hipsparselt.h"
out("FUNCS: "+run(f"grep -oE 'hipsparselt[A-Za-z]+\\(' {H} | sort -u | tr '\\n' ' '"))
out("PRUNE: "+run(f"grep -n 'Prune' {H}"))
out("ALGOSEARCH: "+run(f"grep -n 'MatmulAlgo\\|MatmulSearch\\|ALG_TYPE\\|SEARCH' {H} | head -60"))
out("SPARSEATTR: "+run(f"grep -n 'SPARSE\\|sparsity' {H} | head -80"))
out("DTYPES: "+run(f"grep -n 'HIP_R_16F\\|HIP_R_16BF\\|HIP_R_8I\\|HIP_R_32F\\|dataType\\|DataType' {H} | head -40"))
out("DOCS: "+run("ls ~/src/rocm-libraries/projects/hipsparselt/docs/ 2>/dev/null; ls ~/src/rocm-libraries/projects/hipsparselt/library/ | head -30; grep -rn 'gfx9\\|gfx11\\|gfx12\\|gfx10\\|Supported\\|support' ~/src/rocm-libraries/projects/hipsparselt/README.md | head -40"))
out("CMAKE_TARGETS: "+run("grep -rn 'gfx' ~/src/rocm-libraries/projects/hipsparselt/CMakeLists.txt ~/src/rocm-libraries/projects/hipsparselt/library/CMakeLists.txt 2>/dev/null | head -40"))
out("[done] recon2")
import time; time.sleep(15)
