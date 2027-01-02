#!/usr/bin/env python3
"""iGPU route test 2: combo-install rocBLAS via probe1036 dgemm, and
compile probe1036h from gemm_probe1010.cpp (hipblas-frontend hgrid)
and test hgrid fp32/int8 under the combo env.
Does NOT touch activity.json."""
import os, subprocess

OUT = "~/discovery-9070xt"
EMU = OUT + "/emu1036"
ENV = ("HIP_VISIBLE_DEVICES=2 HSA_OVERRIDE_GFX_VERSION=10.3.0 "
       "LD_LIBRARY_PATH=~/rocblas-combo-install/lib:/opt/rocm/lib ")

def run(cmd, label):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print(f"== {label}: rc={r.returncode}", flush=True)
    print((r.stdout + r.stderr)[:900], flush=True)

run(ENV + OUT + "/probe1036 --arch gfx1030 " +
    f"--mode dgemm --dtype fp64 --a {EMU}/A64.bin --b {EMU}/B64.bin --c {EMU}/Y64.bin --reps 2",
    "combo-install dgemm via probe1036")
print("gemm_probe1010.cpp exists:", os.path.exists(OUT + "/gemm_probe1010.cpp"), flush=True)
if not os.path.exists(OUT + "/probe1036h"):
    run(f"/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1036 -o {OUT}/probe1036h {OUT}/gemm_probe1010.cpp "
        "-I/opt/rocm/include -L/opt/rocm/lib -lhipblas -lhipblaslt -lrocblas -lamdhip64 2>&1 | tail -2",
        "compile probe1036h")
if os.path.exists(OUT + "/probe1036h"):
    run(ENV + OUT + "/probe1036h --arch gfx1030 " +
        f"--mode hgrid --dtype fp32 --a {EMU}/A32.bin --b {EMU}/B32.bin --c {EMU}/Y32.bin --reps 2",
        "probe1036h hgrid fp32 (combo env)")
    run(ENV + OUT + "/probe1036h --arch gfx1030 " +
        f"--mode hgrid --dtype fp16 --a {EMU}/A16.bin --b {EMU}/B16.bin --c {EMU}/Y16.bin --reps 2",
        "probe1036h hgrid fp16 (combo env)")
print("ROUTE TEST DONE", flush=True)
