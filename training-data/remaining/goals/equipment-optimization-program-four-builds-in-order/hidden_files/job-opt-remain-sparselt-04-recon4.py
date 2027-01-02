import subprocess, os
try: os.nice(10)
except: pass
def run(c,t=300):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t,executable="/bin/bash"); return (r.stdout+r.stderr)
def out(s=""): print(s,flush=True)
out("ERRSTR:\n"+run("grep -rn 'no solutions\\|No solutions' ~/src/rocm-libraries/projects/hipsparselt/library/ /opt/rocm/include/ 2>/dev/null | head -20; strings /opt/rocm/lib/libhipsparselt.so.0.2.70204 | grep -i 'no solutions' | head"))
EX="~/src/rocm-libraries/projects/hipsparselt/clients/samples/example_spmm_strided_batched.cpp"
out("EX465-575:\n"+run(f"sed -n '465,575p' {EX}"))
out("EX860-960:\n"+run(f"sed -n '860,975p' {EX}"))
out("[done] recon4")
import time; time.sleep(15)
