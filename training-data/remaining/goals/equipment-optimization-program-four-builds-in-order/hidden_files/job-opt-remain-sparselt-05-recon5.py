import subprocess, os
try: os.nice(10)
except: pass
def run(c,t=600):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t,executable="/bin/bash"); return (r.stdout+r.stderr)
def out(s=""): print(s,flush=True)
H="/opt/rocm/include/hipsparselt/hipsparselt.h"
out("FUNCS: "+run(f"grep -oE 'hipsparselt[A-Za-z]+' {H} | sort -u | tr '\\n' ' '")[:2500])
out("\nDIMS: "+run("grep -n '#define DIM' ~/src/rocm-libraries/projects/hipsparselt/clients/samples/example_spmm_strided_batched.cpp"))
out("LIBFILES:\n"+run("find /opt/rocm -iname '*sparselt*' | head -30; ls /opt/rocm/lib/ | grep -i tensile | head; find /opt/rocm/lib -maxdepth 2 -iname '*hipsparselt*' -o -maxdepth 2 -iname '*Tensile*' 2>/dev/null | head -20"))
out("ARCHSTR: "+run("strings /opt/rocm/lib/libhipsparselt.so.0.2.70204 | grep -oE 'gfx[0-9a-z]+' | sort | uniq -c | sort -rn | head -25"))
out("VALIDATE: "+run("grep -rn 'gfx9\\|gfx11\\|gfx12\\|validate_gpu\\|SUPPORTED' ~/src/rocm-libraries/projects/hipsparselt/cmake/*.cmake 2>/dev/null | head -30; ls ~/src/rocm-libraries/projects/hipsparselt/cmake/"))
out("[done] recon5")
import time; time.sleep(15)
