#!/usr/bin/env python3
"""SWMMAC diagnostic 4: grep the saved-temps assembly for v_swmma, and
unbundle with the correct hipv4 target string."""
import os, subprocess
D = os.path.expanduser('~/why-phase/swmma')
def sh(cmd, t=300, cap=1500):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
    print('$', cmd[:160], flush=True)
    print((r.stdout + r.stderr)[:cap], flush=True)
s = f'{D}/temps/probe_f32_f16-hip-amdgcn-amd-amdhsa-gfx1201.s'
sh(f"grep -oE 'v_[a-z0-9_]+' {s} | sort | uniq -c | sort -rn | head -20")
sh(f"grep -n 'wmma' {s} | head")
co = f'{D}/diag_co.o'
sh(f"rm -f {co}; /opt/rocm/llvm/bin/clang-offload-bundler --unbundle --type=o "
   f"--input={D}/probe_f32_f16 --output={co} --targets=hipv4-amdgcn-amd-amdhsa--gfx1201; ls -la {co}; "
   f"/opt/rocm/llvm/bin/llvm-objdump -d {co} 2>/dev/null | grep -oE 'v_[a-z0-9_]+' | sort | uniq -c | head")
print('DONE', flush=True)
