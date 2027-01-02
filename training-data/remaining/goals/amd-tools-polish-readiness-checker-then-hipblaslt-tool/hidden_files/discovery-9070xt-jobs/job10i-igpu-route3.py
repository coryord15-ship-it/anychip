#!/usr/bin/env python3
"""iGPU route test 3: symlink the combo install's lazy tensile file
to the gfx1030 name the override makes the loader ask for, then test
dgemm + hgrid fp32. Also list any torch installs on the box (the
December iGPU gates ran through a torch-bundled rocBLAS).
Does NOT touch activity.json."""
import os, subprocess

OUT = "~/discovery-9070xt"
EMU = OUT + "/emu1036"
LIB = "~/rocblas-combo-install/lib/rocblas/library"
link = os.path.join(LIB, "TensileLibrary_lazy_gfx1030.dat")
if not os.path.exists(link):
    os.symlink("TensileLibrary_lazy_gfx1036.dat", link)
    print("symlink created:", link, flush=True)
else:
    print("symlink already present", flush=True)

ENV = ("HIP_VISIBLE_DEVICES=2 HSA_OVERRIDE_GFX_VERSION=10.3.0 "
       "LD_LIBRARY_PATH=~/rocblas-combo-install/lib:/opt/rocm/lib ")
def run(cmd, label):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print(f"== {label}: rc={r.returncode}", flush=True)
    print((r.stdout + r.stderr)[:800], flush=True)

run(ENV + OUT + "/probe1036h --arch gfx1030 " +
    f"--mode hgrid --dtype fp32 --a {EMU}/A32.bin --b {EMU}/B32.bin --c {EMU}/Z32.bin --reps 2",
    "hgrid fp32 with gfx1030 lazy symlink")
run(ENV + OUT + "/probe1036 --arch gfx1030 " +
    f"--mode dgemm --dtype fp64 --a {EMU}/A64.bin --b {EMU}/B64.bin --c {EMU}/Z64.bin --reps 2",
    "dgemm with gfx1030 lazy symlink")
r = subprocess.run("find ~ -maxdepth 4 -name 'version.py' -path '*torch*' 2>/dev/null | head -5; "
                   "ls -d ~/*venv* ~/workspace/*venv* 2>/dev/null; "
                   "find ~ -maxdepth 5 -name 'librocblas.so*' -path '*torch*' 2>/dev/null | head -3",
                   shell=True, capture_output=True, text=True)
print("torch hunt:\n" + r.stdout, flush=True)
print("ROUTE TEST 3 DONE", flush=True)
