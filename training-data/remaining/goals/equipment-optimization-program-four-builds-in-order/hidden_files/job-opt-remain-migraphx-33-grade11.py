import subprocess, time, os
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def run(c,timeout=900,env=None):
    e=dict(os.environ); e.update(env or {})
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout,env=e,executable="/bin/bash"); return r.returncode,(r.stdout+r.stderr).strip()
rc,o=run("sed -n '895,930p' ~/migraphx-gfx1010-install/include/migraphx/migraphx.hpp; ls ~/rocblas-gfx1010-install/lib/rocblas/library/ 2>/dev/null | grep -i 1010 | head -3; ls ~/rocblas-combo-install/lib/rocblas/library/ 2>/dev/null | grep -i 1010 | head -3",timeout=120)
print("PSHAPES_API", o[-2200:])
print("[done] grade11-diag")
print("HOLD",flush=True); time.sleep(15)
