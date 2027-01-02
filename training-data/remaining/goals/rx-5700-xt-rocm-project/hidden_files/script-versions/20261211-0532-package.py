#!/usr/bin/env python3
"""Step 7: package the bypass on the box. Folder
~/hipblaslt-bypass-gfx1201/ with the two corrected files,
install/uninstall scripts, README with the honest scope, and
the results table. Prints the final tree.
"""
import subprocess, os

def run(cmd, timeout=300):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return f"HANG after {timeout}s"

PKG = "~/hipblaslt-bypass-gfx1201"
run(f"rm -rf {PKG}; mkdir -p {PKG}/library")
run(f"cp ~/hipblaslt-override/library/TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.dat "
    f"~/hipblaslt-override/library/TensileLibrary_HH_HH_HA_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.dat {PKG}/library/")

readme = r"""# gfx1201 (RX 9070 XT) hipBLASLt pick-table bypass

AMD's hipBLASLt library ships an unfinished winner table for gfx1201:
for a band of FP16 matrix sizes it picks a slow kernel even though a
much faster one ships in the same library. AMD confirmed this in
ROCm/rocm-libraries issue #16604; their fix (PR #16616) was still
unmerged as of 2026-12-10. This package is a stopgap built by
measuring every candidate kernel on a real RX 9070 XT and correcting
the table entries for the sizes that were at least 1.2x off.

## What it fixes

14 sizes (FP16 in, FP32 accumulate, N=K=2048 and N=K=4096 families).
Default pick before -> after, sustained TFLOPS on the test card:

  1024x2048: 45.6 -> ~150   (the worst hole, 3.3x)
   512x2048: 108 -> ~150
   768x2048:  85 -> ~144
   896x2048:  86 -> ~140
   640x2048:  73 -> ~123
   256x2048:  72 -> ~106
  3712x2048:  70 -> ~150
  1024x4096:  84 -> ~168
   768x4096:  90 -> ~172
   256x4096:  84 -> ~164
   896x4096:  88 -> ~154
   640x4096:  83 -> ~155
   128x4096:  84 -> ~125
   128x2048:  33 -> ~51 (winner verified; isolated gain within noise)

Every winner's math was verified against a float64 CPU anchor, with
an RX 5700 XT running from-source rocBLAS as the independent witness.
Healthy sizes are untouched: the corrected files differ from stock by
exactly 14 table entries (file sizes +350 and +26 bytes).

## Install

    ./install.sh

copies `library/` to ~/hipblaslt-override/library and prints the one
environment variable to set:

    export HIPBLASLT_TENSILE_LIBPATH=$HOME/hipblaslt-override/library

That variable is hipBLASLt's own documented override hook (see
rocblaslt_secure_env.hpp in rocm-libraries). Nothing under /opt/rocm
is modified.

## Uninstall

    ./uninstall.sh

removes the side copy; unset the variable and you are byte-for-byte
back to stock.

## Honest scope

- Covers the contraction layout that was swept (the Ailk_Bljk FP16
  HPA family, bias and no-bias files). An application making the
  standard heuristic request at the 14 sizes gets the fast kernel.
- PyTorch reaches the library with the operands swapped (it asks for
  M=2048, N=1024, NN layout, big workspace), which is governed by a
  different table file this package does not touch. Measured there:
  ~86 TF stock at the worst shape - better than the 45.6 hole, still
  short of the ~150 the hardware does. Same disease, second file;
  fixing it is a follow-on sweep.
- llama.cpp with quantized (Q4/Q8) models mostly uses its own
  kernels, not this library; it runs identically with the bypass on
  or off (verified, no regression).
- When AMD ships the real fix, retire this: unset the variable.

## Method in one paragraph

Sweep all 425 candidate kernels per size on the card (two full
families, 128 sizes), keep only sizes where the best beats the
default pick by >= 1.2x, verify each winner's output against a
float64 anchor, add one Matching-table entry per size to a side copy
of the library files (msgpack), and prove the default pick under the
override is exactly the verified winner at every fixed size.
"""
with open(PKG + "/README.md", "w") as f:
    f.write(readme)

install = """#!/bin/sh
set -e
mkdir -p "$HOME/hipblaslt-override"
rm -rf "$HOME/hipblaslt-override/library"
cp -r "$(dirname "$0")/library" "$HOME/hipblaslt-override/library"
echo "Installed. Now set:"
echo "  export HIPBLASLT_TENSILE_LIBPATH=$HOME/hipblaslt-override/library"
"""
uninstall = """#!/bin/sh
rm -rf "$HOME/hipblaslt-override"
echo "Removed. Unset HIPBLASLT_TENSILE_LIBPATH to complete the uninstall."
"""
with open(PKG + "/install.sh", "w") as f:
    f.write(install)
with open(PKG + "/uninstall.sh", "w") as f:
    f.write(uninstall)
run(f"chmod +x {PKG}/install.sh {PKG}/uninstall.sh")
print(run(f"cd ~ && tar czf hipblaslt-bypass-gfx1201.tar.gz hipblaslt-bypass-gfx1201 && find {PKG} -type f | sort && ls -la ~/hipblaslt-bypass-gfx1201.tar.gz"), flush=True)
print("DONE_PACKAGE", flush=True)
