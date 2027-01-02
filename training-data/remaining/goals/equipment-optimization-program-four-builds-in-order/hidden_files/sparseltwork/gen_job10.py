cpp=open("sparseltwork/sparselt_harness.cpp").read()
tpl=r'''import subprocess, os, time, json
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s,flush=True)
def hb(m=""): out("[hb] "+time.strftime("%H:%M:%S")+" "+m)
def run(c,t=2400,env=None):
    e=dict(os.environ); e.update(env or {})
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t,env=e,executable="/bin/bash"); return r.returncode,(r.stdout+r.stderr)
def run2(c,t=2400,env=None):
    rc,oo=run(c,t,env); return oo
W="~/sparselt-diag"
run("for a in 0000:07:00.0 0000:07:00.1; do echo on | sudo -n tee /sys/bus/pci/devices/$a/power/control >/dev/null 2>&1; echo \"$a control=$(cat /sys/bus/pci/devices/$a/power/control)\"; done")
CPP = __CPP_REPR__
open(W+"/harness.cpp","w").write(CPP)
rc,o=run("/opt/rocm/bin/hipcc -O2 -std=c++17 --offload-arch=gfx1010 --offload-arch=gfx1201 -I/opt/rocm/include -o "+W+"/harness "+W+"/harness.cpp -L/opt/rocm/lib -lhipsparselt > "+W+"/compile.log 2>&1; echo RC=$?; grep -E 'error:' "+W+"/compile.log | head -10")
out("COMPILE "+o)
out("STATUS_ENUM: "+run2("grep -n -A 16 'typedef enum.*hipsparseStatus_t\\|HIPSPARSE_STATUS_SUCCESS' /opt/rocm/include/hipsparse/hipsparse.h 2>/dev/null | head -30; grep -rn 'HIPSPARSE_STATUS' /opt/rocm/include/hipsparselt/hipsparselt.h | head -5"))
out("LAZY_FILES: "+run2("ls /opt/rocm/lib/hipsparselt/library/ | grep -i lazy; ls /opt/rocm/lib/hipsparselt/library/*.dat | head -3; ls /opt/rocm/lib/hipsparselt/library/ | grep -c 'gfx942\\|gfx950'"))
NCASES=13
for vis,arch,extra in [("0","gfx1201",{"TENSILE_AUTO_GSU_ALGO":"1"}),("1","gfx1010",{})]:
    env={"HIP_VISIBLE_DEVICES":vis}; env.update(extra)
    out("##### CHIP "+arch+" #####")
    for i in range(NCASES):
        rc,o=run("timeout 300 "+W+"/harness "+str(i)+" 2>&1; echo RC=$?", t=400, env=env)
        lines=[l for l in o.splitlines() if l.startswith("CASE") or l.startswith("DEVICE") or "hipsparselt_error" in l or "no solutions" in l or l.startswith("RC=") or "multiple of 8" in l]
        out("CASEIDX "+str(i)+" "+" || ".join(lines))
    hb("chip done "+arch)
out("[done] experiments2")
time.sleep(15)
'''
job=tpl.replace("__CPP_REPR__", repr(cpp))
open("job-opt-remain-sparselt-10-experiments2.py","w").write(job)
import ast; ast.parse(job); print("ok", len(job))
