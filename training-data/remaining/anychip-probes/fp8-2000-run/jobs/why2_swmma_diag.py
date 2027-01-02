#!/usr/bin/env python3
"""SWMMAC diagnostic: why did the disassembly grep come up empty?
Extract the gfx1201 code object from the f32_f16 probe binary verbosely
and inspect the kernel body."""
import os, subprocess
D = os.path.expanduser('~/why-phase/swmma')
def sh(cmd, t=300):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
    print('$', cmd[:160], flush=True)
    print((r.stdout + r.stderr)[:2500], flush=True)
    return r
exe = os.path.join(D, 'probe_f32_f16')
sh(f"ls -la {D} | head -30; file {exe}")
sh(f"/opt/rocm/llvm/bin/llvm-objdump -d {exe} 2>&1 | grep -c wmma; "
   f"/opt/rocm/llvm/bin/llvm-objdump -d {exe} 2>&1 | head -20")
co = os.path.join(D, 'diag_co.o')
sh(f"rm -f {co}; /opt/rocm/llvm/bin/clang-offload-bundler --unbundle --type=o "
   f"--input={exe} --output={co} --targets=hip-amdgcn-amd-amdhsa--gfx1201; ls -la {co}")
sh(f"/opt/rocm/llvm/bin/llvm-objdump -d {co} 2>/dev/null | grep -oE 'v_[a-z0-9_]+' | sort | uniq -c | sort -rn | head -25")
sh(f"/opt/rocm/llvm/bin/llvm-objdump -d {co} 2>/dev/null | grep -n 'wmma\\|swmma' | head -10")
print('DONE', flush=True)
