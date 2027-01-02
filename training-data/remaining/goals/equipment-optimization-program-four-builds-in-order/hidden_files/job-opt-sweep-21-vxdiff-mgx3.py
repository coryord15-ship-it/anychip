#!/usr/bin/env python3
import os, subprocess, time
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=900, env=None):
    e=dict(os.environ); e.update(env or {})
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e, executable="/bin/bash")
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -9, f"ERR {ex}"
W="~/sweep/rem"
# patch vx to dump diffs
rc,o=run(f"python3 - <<'EOF'\ns=open('{W}/vx.cpp').read()\ns=s.replace('printf(\"OPENVX bad=%d/%d VERDICT %s\\\\n\",bad,Wd*Ht,(bad==0?\"PASS\":\"FAIL\"));', 'printf(\"OPENVX bad=%d/%d\\\\n\",bad,Wd*Ht); int shown=0; for(int y=0;y<Ht&&shown<24;y++) for(int x=0;x<Wd&&shown<24;x++){{ int i=y*Wd+x; if(abs((int)got[i]-(int)ref[i])>1){{ printf(\"DIFF x=%d y=%d got=%d ref=%d src=%d\\\\n\",x,y,got[i],ref[i],img[i]); shown++; }} }} int ibad=0; for(int y=1;y<Ht-1;y++) for(int x=1;x<Wd-1;x++) if(abs((int)got[y*Wd+x]-(int)ref[y*Wd+x])>1) ibad++; printf(\"INTERIOR bad=%d/%d VERDICT %s\\\\n\",ibad,(Wd-2)*(Ht-2),(ibad==0?\"PASS\":\"FAIL\"));')\nopen('{W}/vx.cpp','w').write(s); print('patched')\nEOF")
out(o[:200])
ARCH="--offload-arch=gfx1010 --offload-arch=gfx1201 --offload-arch=gfx1036"
rc,o=run(f"/opt/rocm/bin/hipcc -O2 -std=c++17 {ARCH} -I/opt/rocm/include -I/opt/rocm/include/mivisionx -o {W}/vx {W}/vx.cpp -L/opt/rocm/lib -lopenvx > {W}/vx-compile.log 2>&1; echo RC=$?; grep error: {W}/vx-compile.log | head -3", timeout=900)
out("COMPILE vx: "+o[-400:])
for sub,arch,env in [("9070","gfx1201",{"TENSILE_AUTO_GSU_ALGO":"1"}),("5700","gfx1010",{})]:
    rc,o=run(f"timeout 120 {W}/vx '{sub}' '{arch}' 2>&1; echo RUN_RC=$?", timeout=180, env=env)
    out(f"RUN vx {arch}: {o.strip()[-1600:]}")
mgx3=r'''
import migraphx, numpy as np
try:
    prog = migraphx.program()
    m = prog.get_main_module()
    shp = migraphx.shape(type="float_type", lens=[2,3])
    x = m.add_parameter("X", shp)
    r = m.add_instruction(migraphx.op("relu"), [x])
    m.add_return([r])
    print("BUILT", prog.get_parameter_names())
    prog.compile(migraphx.get_target("gpu"))
    print("COMPILE GPU OK")
    xv = np.array([[-1.0,2.0,-3.0],[4.0,-5.0,6.0]], dtype=np.float32)
    outp = prog.run({"X": migraphx.argument(xv)})
    got = np.array(outp[0]); ref = np.maximum(xv,0)
    print("RUN maxerr", float(np.max(np.abs(got-ref))), "VERDICT", "PASS" if np.allclose(got,ref,atol=1e-6) else "FAIL")
except Exception as e:
    print("MGX3 ERR", type(e).__name__, str(e)[:400])
'''
open(f"{W}/mgx3.py","w").write(mgx3)
for vis,arch,extra in [("1","gfx1010",{}),("0","gfx1201",{"TENSILE_AUTO_GSU_ALGO":"1"}),("2","gfx1036",{"HSA_OVERRIDE_GFX_VERSION":"10.3.6"})]:
    env={"HIP_VISIBLE_DEVICES":vis}; env.update(extra)
    rc,o=run(f"timeout 300 python3 {W}/mgx3.py 2>&1 | tail -5", timeout=360, env=env)
    out(f"MIGRAPHX3 {arch}: {o.strip()[-900:]}")
out("[done] vxdiff-mgx3")
