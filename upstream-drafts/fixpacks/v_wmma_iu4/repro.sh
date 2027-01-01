#!/bin/sh
# DRAFT - NOT POSTED
# CPU path (CI / no GPU):
set -eu
HERE=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
python3 "$HERE/cpu_reference.py"
if command -v g++ >/dev/null 2>&1; then
  g++ -O0 -std=c++17 "$HERE/cpu_reference.cpp" -o "$HERE/cpu_reference"
  "$HERE/cpu_reference"
fi
# Live GPU path (owner/Joe; skipped when hipcc or the device is absent):
if command -v hipcc >/dev/null 2>&1; then
  hipcc --offload-arch=gfx1201 -O2 -std=c++17 \
    "$HERE/kernel/int4_wmma_gfx1201.hip" -o "$HERE/int4_wmma_gfx1201"
  "$HERE/int4_wmma_gfx1201"
else
  echo "hipcc not present: GPU live run is the owner/Joe step"
fi
