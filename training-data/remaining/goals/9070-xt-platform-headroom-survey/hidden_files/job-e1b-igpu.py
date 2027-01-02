#!/usr/bin/env python3
"""Survey E1b: fix the __half include, rebuild both arch binaries, run the
role benches: iGPU binary on the gfx1036 device (native index 2), 9070 binary
on device 0 for the zero-copy-over-PCIe comparison."""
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
if "hip_fp16" not in src:
    src = src.replace("#include <hip/hip_runtime.h>", "#include <hip/hip_runtime.h>\n#include <hip/hip_fp16.h>")
    open(f"{D}/igpu_roles.cpp", "w").write(src)
for arch, name in [("gfx1036", "igpu"), ("gfx1201", "d9070")]:
    rc, o = run(f"cd {D} && /opt/rocm/bin/hipcc -O3 --offload-arch={arch} igpu_roles.cpp -o roles_{name} 2>&1 | grep -E 'error' | head -5; test -x roles_{name} && echo BUILD_OK_{name}")
    out(f"== build {name}: {o.strip()[-200:]}")
rc, o = run(f"{D}/roles_igpu 2 2>&1 | head -20", timeout=1200)
out(f"== iGPU run (no override) rc={rc}"); out(o[-1500:])
if "ERR" in o or rc != 0:
    rc, o = run(f"{D}/roles_igpu 2 2>&1 | head -20", timeout=1200, env={"HSA_OVERRIDE_GFX_VERSION": "10.3.6"})
    out(f"== iGPU run (HSA override 10.3.6) rc={rc}"); out(o[-1500:])
rc, o = run(f"{D}/roles_d9070 0 2>&1 | grep -E 'DEV|USING|ZC_READ|GATHER|REPACK|FP64' | head -12", timeout=1200, env={"HIP_VISIBLE_DEVICES": "0"})
out(f"== 9070 run rc={rc}"); out(o[-1200:])
out("E1B DONE")
