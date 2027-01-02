#!/usr/bin/env python3
"""iGPU route test 4: symlink every gfx1036-named file in the combo
library to its gfx1030 twin (the identity the override presents),
then retest hgrid fp32 + dgemm. Reversible (symlinks only, in a
project-owned side prefix). Does NOT touch activity.json."""
import os, subprocess

LIB = "~/rocblas-combo-install/lib/rocblas/library"
made = 0
for f in sorted(os.listdir(LIB)):
    if "gfx1036" in f:
        twin = os.path.join(LIB, f.replace("gfx1036", "gfx1030"))
        if not os.path.exists(twin):
            os.symlink(f, twin); made += 1
print(f"gfx1030 symlinks created: {made}", flush=True)

OUT = "~/discovery-9070xt"
EMU = OUT + "/emu1036"
ENV = ("HIP_VISIBLE_DEVICES=2 HSA_OVERRIDE_GFX_VERSION=10.3.0 "
       "LD_LIBRARY_PATH=~/rocblas-combo-install/lib:/opt/rocm/lib ")
def run(cmd, label):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print(f"== {label}: rc={r.returncode}", flush=True)
    print((r.stdout + r.stderr)[:800], flush=True)

run(ENV + OUT + "/probe1036h --arch gfx1030 " +
    f"--mode hgrid --dtype fp32 --a {EMU}/A32.bin --b {EMU}/B32.bin --c {EMU}/W32.bin --reps 2",
    "hgrid fp32 after symlink sweep")
run(ENV + OUT + "/probe1036 --arch gfx1030 " +
    f"--mode dgemm --dtype fp64 --a {EMU}/A64.bin --b {EMU}/B64.bin --c {EMU}/W64.bin --reps 2",
    "dgemm after symlink sweep")
print("ROUTE TEST 4 DONE", flush=True)
