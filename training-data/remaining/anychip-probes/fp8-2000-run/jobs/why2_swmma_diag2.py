#!/usr/bin/env python3
"""SWMMAC diagnostic 2: the probe binaries have no device bundle.
Try compile variants on probe_f32_f16.cpp and find which embeds gfx1201 code."""
import os, subprocess
D = os.path.expanduser('~/why-phase/swmma')
def sh(cmd, t=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
    print('$', cmd[:170], flush=True)
    print((r.stdout + r.stderr)[:1200], flush=True)
src = os.path.join(D, 'probe_f32_f16.cpp')
sh(f"head -5 {src}; grep -c 'hip_runtime' {src}")
# variant A: -x hip
sh(f"/opt/rocm/bin/hipcc -O2 -x hip --offload-arch=gfx1201 {src} -o {D}/vA 2>&1 | head -5; "
   f"ls -la {D}/vA; /opt/rocm/llvm/bin/clang-offload-bundler --list --input={D}/vA --type=o 2>&1 | head -5")
# variant B: .hip.cpp extension
sh(f"cp {src} {D}/probeB.hip.cpp; /opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 {D}/probeB.hip.cpp -o {D}/vB 2>&1 | head -5; "
   f"ls -la {D}/vB; /opt/rocm/llvm/bin/clang-offload-bundler --list --input={D}/vB --type=o 2>&1 | head -5")
# variant C: session-1 int4 build line on its own source, sanity check
sh(f"ls -la ~/why-phase/int4/ | head; /opt/rocm/llvm/bin/clang-offload-bundler --list --input=$HOME/why-phase/int4/int4_v1 --type=o 2>&1 | head -5")
print('DONE', flush=True)
