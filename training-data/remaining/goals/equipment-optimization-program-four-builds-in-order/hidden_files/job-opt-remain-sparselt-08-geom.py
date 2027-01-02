import subprocess, os
try: os.nice(10)
except: pass
def run(c,t=300):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t,executable="/bin/bash"); return (r.stdout+r.stderr)
def out(s=""): print(s,flush=True)
EX="~/src/rocm-libraries/projects/hipsparselt/clients/samples/example_spmm_strided_batched.cpp"
out("EX620-800:\n"+run(f"sed -n '620,800p' {EX}"))
out("[done] geom")
import time; time.sleep(15)
