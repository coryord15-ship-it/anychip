#!/bin/bash
# C7 raw-HIP build (run on the PC). The iGPU's gfx arch is read from
# rocminfo at build time — device numbering/arch is never assumed in this
# program (standing rule). Finds the gfx103* (integrated RDNA2-class) arch;
# override with ARCH=gfxXXXX if rocminfo names it differently.
set -e
cd "$(dirname "$0")"
ARCH="${ARCH:-$(rocminfo 2>/dev/null | grep -oE 'gfx103[0-9]' | head -1)}"
[ -z "$ARCH" ] && { echo "no gfx103* arch in rocminfo; set ARCH= explicitly"; exit 1; }
echo "building for $ARCH"
hipcc -O2 --offload-arch="$ARCH" -o raw_hip_igpu raw_hip_igpu.cu -lhipblas
echo "BUILD OK: ./raw_hip_igpu <device_ordinal> [size]"
echo "find the iGPU ordinal first: rocminfo | grep -A2 'Name:' or hipinfo"
