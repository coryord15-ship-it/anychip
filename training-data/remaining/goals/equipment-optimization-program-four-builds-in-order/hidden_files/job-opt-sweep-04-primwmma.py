#!/usr/bin/env python3
import os, subprocess, time, json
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
W="~/sweep/hdr"
hb("prim recompile full log")
rc,o=run(f"/opt/rocm/bin/hipcc -O2 -std=c++17 --offload-arch=gfx1010 --offload-arch=gfx1201 --offload-arch=gfx1036 -I/opt/rocm/include -o {W}/prim {W}/prim.cpp > {W}/prim-compile.log 2>&1; echo RC=$?; grep -E 'error:' {W}/prim-compile.log | head -10; ls -la {W}/prim 2>&1")
out("PRIMCOMPILE "+o[:3000])
if os.path.exists("/nonexistent"): pass
rc,o=run(f"ls {W}/prim 2>/dev/null && echo PRIM_BIN_OK || echo PRIM_BIN_MISSING")
out(o.strip())
CHIPS=[("5700","gfx1010",{}),("9070","gfx1201",{"TENSILE_AUTO_GSU_ALGO":"1"}),("Graphics","gfx1036",{"HSA_OVERRIDE_GFX_VERSION":"10.3.6"})]
for sub,arch,env in CHIPS:
    rc,o=run(f"timeout 120 {W}/prim '{sub}' '{arch}' 2>&1; echo RUN_RC=$?", timeout=200, env=env)
    out(f"RUN prim {arch}: {o.strip()[-700:]}")
hb("wmma per-arch compiles")
for arch in ["gfx1010","gfx1201","gfx1036"]:
    rc,o=run(f"/opt/rocm/bin/hipcc -O2 -std=c++17 --offload-arch={arch} --offload-arch=gfx1201 -I/opt/rocm/include -o {W}/wmma-{arch} {W}/wmma.cpp > {W}/wmma-{arch}.log 2>&1; echo RC=$?; grep -E 'error:' {W}/wmma-{arch}.log | head -6; ls -la {W}/wmma-{arch} 2>&1 | head -2", timeout=900)
    out(f"WMMACOMPILE {arch}: {o[:2500]}")
for sub,arch,env in CHIPS:
    rc,o=run(f"timeout 120 {W}/wmma-{arch} '{sub}' '{arch}' 2>&1; echo RUN_RC=$?", timeout=200, env=env)
    out(f"RUN wmma {arch}: {o.strip()[-700:]}")
out("[done] sweep-primwmma")
