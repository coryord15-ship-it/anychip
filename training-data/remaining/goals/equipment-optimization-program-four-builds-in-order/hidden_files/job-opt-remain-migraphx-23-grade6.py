import subprocess, time, os
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def run(c,timeout=900,env=None):
    e=dict(os.environ); e.update(env or {})
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout,env=e); return r.returncode,(r.stdout+r.stderr).strip()
rc,o=run("grep -n 'struct shape' ~/migraphx-gfx1010-install/include/migraphx/migraphx.hpp | head -3; sed -n \"$(grep -n 'struct shape :' ~/migraphx-gfx1010-install/include/migraphx/migraphx.hpp | head -1 | cut -d: -f1),+55p\" ~/migraphx-gfx1010-install/include/migraphx/migraphx.hpp",timeout=120)
print("SHAPE_API", o[-3000:])
print("[done] grade6-diag")
print("HOLD",flush=True); time.sleep(15)
