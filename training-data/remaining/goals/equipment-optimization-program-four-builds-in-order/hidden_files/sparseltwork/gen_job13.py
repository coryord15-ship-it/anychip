cpp=open("sparseltwork/sparselt_harness_pf.cpp").read()
tpl=r'''import subprocess, os, time
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s,flush=True)
def run(c,t=2400,env=None):
    e=dict(os.environ); e.update(env or {})
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t,env=e,executable="/bin/bash"); return r.returncode,(r.stdout+r.stderr)
W="~/sparselt-diag"
run("for a in 0000:07:00.0 0000:07:00.1; do echo on | sudo -n tee /sys/bus/pci/devices/$a/power/control >/dev/null 2>&1; done")
CPP = __CPP_REPR__
open(W+"/harness_pf.cpp","w").write(CPP)
rc,o=run("/opt/rocm/bin/hipcc -O2 -std=c++17 --offload-arch=gfx1010 --offload-arch=gfx1201 -I/opt/rocm/include -o "+W+"/harness_pf "+W+"/harness_pf.cpp -L/opt/rocm/lib -lhipsparselt > "+W+"/compile_pf.log 2>&1; echo RC=$?; grep -E 'error:' "+W+"/compile_pf.log | head -5")
out("COMPILE "+o)
rc,o=run("ls -la /opt/rocm/lib/hipsparselt/library/TensileLibrary_lazy* 2>&1; ls /opt/rocm/lib/hipsparselt/library/ | grep -iE 'lazy|gfx1201|gfx1010' | head; echo ---; grep -rn 'no solutions' /opt/rocm/lib/hipsparselt/library/*.dat 2>/dev/null | head -2; strings /opt/rocm/lib/libhipsparselt.so.0.2.70204 | grep -i 'solutions' | head -3")
out("LAZY "+o)
for vis,arch,extra in [("0","gfx1201",{"TENSILE_AUTO_GSU_ALGO":"1"}),("1","gfx1010",{})]:
    env={"HIP_VISIBLE_DEVICES":vis}; env.update(extra)
    for i in [1,8]:
        rc,o=run("timeout 300 "+W+"/harness_pf "+str(i)+" 2>&1; echo RC=$?", t=400, env=env)
        keep=[l for l in o.splitlines() if l.startswith(("CASE","DEVICE","STAGE","RC=")) or "hipsparselt_error" in l or "no solutions" in l]
        out(arch+" PF IDX"+str(i)+" || "+" || ".join(keep))
out("[done] prunefirst")
time.sleep(15)
'''
open("job-opt-remain-sparselt-13-prunefirst.py","w").write(tpl.replace("__CPP_REPR__", repr(cpp)))
import ast; ast.parse(open("job-opt-remain-sparselt-13-prunefirst.py").read()); print("ok")
