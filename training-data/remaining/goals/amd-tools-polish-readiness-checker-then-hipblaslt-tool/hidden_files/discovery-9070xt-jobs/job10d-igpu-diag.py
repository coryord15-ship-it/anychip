#!/usr/bin/env python3
"""iGPU probe diagnostic: full output for single calls under the
override env (HIP_VISIBLE_DEVICES=2 + HSA_OVERRIDE 10.3.0).
Read-only diagnostic; does NOT touch activity.json."""
import subprocess

OUT = "~/discovery-9070xt"
EMU = OUT + "/emu1036"
PROBE = OUT + "/probe1036"
ENV = ("HIP_VISIBLE_DEVICES=2 HSA_OVERRIDE_GFX_VERSION=10.3.0 "
       "LD_LIBRARY_PATH=~/rocblas-gfx1036-install/lib:/opt/rocm/lib ")

def run(label, args):
    r = subprocess.run(ENV + PROBE + " --arch gfx1030 " + args, shell=True, capture_output=True, text=True)
    print(f"== {label}: rc={r.returncode}", flush=True)
    print((r.stdout + r.stderr)[:1500], flush=True)

run("grid fp32", f"--mode grid --dtype fp32 --a {EMU}/A32.bin --b {EMU}/B32.bin --c {EMU}/X32.bin --reps 2")
run("dgemm", f"--mode dgemm --dtype fp64 --a {EMU}/A64.bin --b {EMU}/B64.bin --c {EMU}/X64.bin --reps 2")
run("tf32 mode", f"--mode tf32 --dtype fp32 --a {EMU}/A32.bin --b {EMU}/B32.bin --c {EMU}/Xtf.bin --reps 2")
print("DIAG DONE", flush=True)
