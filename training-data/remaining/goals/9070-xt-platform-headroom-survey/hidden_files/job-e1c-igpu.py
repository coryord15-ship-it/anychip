#!/usr/bin/env python3
"""Survey E1c: fix the timeit lambda (HK macro's `return 2` conflicts with the
lambda's deduced float return), rebuild, run both device benches."""
import os, subprocess
os.nice(10)
HOME = "~"
D = f"{HOME}/survey/e"
def out(s=""): print(s, flush=True)
def run(cmd, timeout=1200, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
src = open(f"{D}/igpu_roles.cpp").read()
old = """    auto timeit = [&](auto fn, int reps){ fn(); HK(hipDeviceSynchronize());
        hipEvent_t a,b; hipEventCreate(&a); hipEventCreate(&b); hipEventRecord(a);
        for (int i=0;i<reps;i++) fn(); hipEventRecord(b); HK(hipDeviceSynchronize());
        float ms; hipEventElapsedTime(&ms, a, b); return ms/reps; };"""
new = """    auto timeit = [&](auto fn, int reps) -> float { fn(); hipDeviceSynchronize();
        hipEvent_t a,b; hipEventCreate(&a); hipEventCreate(&b); hipEventRecord(a);
        for (int i=0;i<reps;i++) fn(); hipEventRecord(b); hipDeviceSynchronize();
        float ms = 0; hipEventElapsedTime(&ms, a, b); return ms/reps; };"""
assert old in src
src = src.replace(old, new)
open(f"{D}/igpu_roles.cpp", "w").write(src)
for arch, name in [("gfx1036", "igpu"), ("gfx1201", "d9070")]:
    rc, o = run(f"cd {D} && /opt/rocm/bin/hipcc -O3 --offload-arch={arch} igpu_roles.cpp -o roles_{name} 2>&1 | grep -E 'error' | head -5; test -x roles_{name} && echo BUILD_OK_{name}")
    out(f"== build {name}: {o.strip()[-200:]}")
rc, o = run(f"{D}/roles_igpu 2 2>&1 | head -22", timeout=1200)
out(f"== iGPU run (no override) rc={rc}"); out(o[-1600:])
if "ERR" in o or "USING" not in o:
    rc, o = run(f"{D}/roles_igpu 2 2>&1 | head -22", timeout=1200, env={"HSA_OVERRIDE_GFX_VERSION": "10.3.6"})
    out(f"== iGPU run (HSA override) rc={rc}"); out(o[-1600:])
rc, o = run(f"{D}/roles_d9070 0 2>&1 | grep -E 'DEV|USING|ZC_READ|GATHER|REPACK|FP64' | head -12", timeout=1200, env={"HIP_VISIBLE_DEVICES": "0"})
out(f"== 9070 run rc={rc}"); out(o[-1200:])
out("E1C DONE")
