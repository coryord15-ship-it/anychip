import subprocess, os
try: os.nice(10)
except: pass
def run(c,t=600):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t,executable="/bin/bash"); return (r.stdout+r.stderr)
def out(s=""): print(s,flush=True)
H="/opt/rocm/include/hipsparselt/hipsparselt.h"
out("FUNCS: "+run(f"grep -oE 'hipsparseLt[A-Za-z]+' {H} | sort -u | tr '\\n' ' '")[:2800])
out("\nLIBDIR:\n"+run("ls -R /opt/rocm/lib/hipsparselt/ | head -60; du -sh /opt/rocm/lib/hipsparselt/"))
out("SUPPORTED_CMAKE:\n"+run("sed -n '1,30p' ~/src/rocm-libraries/projects/hipsparselt/cmake/hipsparselt_supported_architectures.cmake"))
out("README190:\n"+run("sed -n '190,216p' ~/src/rocm-libraries/projects/hipsparselt/README.md"))
out("[done] recon6")
import time; time.sleep(15)
