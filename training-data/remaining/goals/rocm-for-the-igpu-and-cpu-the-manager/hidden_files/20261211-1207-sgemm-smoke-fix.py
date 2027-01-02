#!/usr/bin/env python3
"""Fix the Stage E SGEMM smoke: first print the actual
compile errors from the stage E run, then rebuild the
harness with the HIP language flag the errors call for,
and run it on the iGPU against the side-install rocBLAS.
Verdict = maxerr/bad counts vs the CPU reference."""
import subprocess, os

WORK = "~/joe-link/gap-probe"
PFX = "~/rocblas-gfx1036-install"

def run(cmd, timeout=180, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

rc, out = run(f"ls {WORK}/sgemm1036.cpp && head -3 {WORK}/sgemm1036.cpp", 30)
print("SRC: " + out.replace("\n", " | ")[:200], flush=True)
# Show the real errors from a fresh plain attempt.
rc, out = run(f"/opt/rocm/bin/amdclang++ -O2 -I/opt/rocm/include -c {WORK}/sgemm1036.cpp -o /tmp/sg.o 2>&1 | head -8", 180)
print(f"PLAIN_COMPILE rc={rc}: " + out.replace("\n", " | ")[:700], flush=True)
# HIP-language build (the usual fix for hipMalloc declarations).
rc, out = run(f"/opt/rocm/bin/amdclang++ -x hip --offload-arch=gfx1036 -O2 -I/opt/rocm/include {WORK}/sgemm1036.cpp -o {WORK}/sgemm1036 -L{PFX}/lib -lrocblas -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,{PFX}/lib 2>&1 | tail -4", 300)
print(f"HIP_BUILD rc={rc}: " + out[:400], flush=True)
if rc == 0:
    print("SMOKE_LDD: " + run(f"LD_LIBRARY_PATH={PFX}/lib ldd {WORK}/sgemm1036 | grep rocblas", 30)[1], flush=True)
    rc, out = run(f"LD_LIBRARY_PATH={PFX}/lib timeout 240 {WORK}/sgemm1036 2>&1 | grep -av TensileLibrary | tail -3",
                  280, {"HIP_VISIBLE_DEVICES": "2"})
    print(f"SMOKE_RUN rc={rc}: " + out.replace("\n", " | ")[:400], flush=True)
print("DONE_SGEMM_FIX", flush=True)
