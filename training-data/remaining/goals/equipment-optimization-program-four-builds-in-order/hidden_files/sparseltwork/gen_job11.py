cpp=open("sparseltwork/sparselt_harness.cpp").read()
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
open(W+"/harness.cpp","w").write(CPP)
rc,o=run("/opt/rocm/bin/hipcc -O2 -std=c++17 --offload-arch=gfx1010 --offload-arch=gfx1201 -I/opt/rocm/include -o "+W+"/harness "+W+"/harness.cpp -L/opt/rocm/lib -lhipsparselt > "+W+"/compile.log 2>&1; echo RC=$?; grep -E 'error:' "+W+"/compile.log | head -5")
out("COMPILE "+o)
for vis,arch,extra in [("0","gfx1201",{"TENSILE_AUTO_GSU_ALGO":"1"}),("1","gfx1010",{})]:
    env={"HIP_VISIBLE_DEVICES":vis}; env.update(extra)
    for i in [1,2,8,10]:
        rc,o=run("timeout 300 "+W+"/harness "+str(i)+" 2>&1; echo RC=$?", t=400, env=env)
        keep=[l for l in o.splitlines() if l.startswith(("CASE","DEVICE","STAGE","RC=")) or "hipsparselt_error" in l or "no solutions" in l]
        out(arch+" IDX"+str(i)+" || "+" || ".join(keep))
out("[done] stageprobe")
time.sleep(15)
'''
open("job-opt-remain-sparselt-11-stageprobe.py","w").write(tpl.replace("__CPP_REPR__", repr(cpp)))
import ast; ast.parse(open("job-opt-remain-sparselt-11-stageprobe.py").read()); print("ok")
