#!/usr/bin/env python3
"""SWMMAC diagnostic 3: where is the device code? Bundle listing, strings,
and a --save-temps compile to inspect the device object directly."""
import os, subprocess
D = os.path.expanduser('~/why-phase/swmma')
def sh(cmd, t=600, cap=1500):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
    print('$', cmd[:170], flush=True)
    print((r.stdout + r.stderr)[:cap], flush=True)
src = os.path.join(D, 'probe_f32_f16.cpp')
sh(f"/opt/rocm/llvm/bin/clang-offload-bundler --list --input={D}/vA --type=o; echo RC=$?")
sh(f"/opt/rocm/llvm/bin/clang-offload-bundler --list --input=$HOME/why-phase/int4/int4_v1 --type=o; echo RC=$?")
sh(f"strings {D}/vA | grep -iE 'gfx|amdgcn' | head -8; echo ---; strings $HOME/why-phase/int4/int4_v1 | grep -iE 'gfx|amdgcn' | head -8")
os.makedirs(f'{D}/temps', exist_ok=True)
sh(f"cd {D}/temps && /opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 --save-temps -c {src} -o probe.o 2>&1 | head -8; ls -la", 600)
sh(f"ls {D}/temps/ | head -20")
print('DONE', flush=True)
