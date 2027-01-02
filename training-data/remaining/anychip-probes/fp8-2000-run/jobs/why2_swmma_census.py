#!/usr/bin/env python3
"""SWMMAC census: per-variant instruction confirmation. Compile each probe
source with --save-temps and grep its gfx1201 assembly for the v_swmma
instruction of that variant."""
import os, subprocess
D = os.path.expanduser('~/why-phase/swmma')
def sh(cmd, t=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
    return r.returncode, (r.stdout + r.stderr)
VARIANTS = ['f32_f16', 'f32_bf16', 'f16_f16', 'bf16_bf16', 'iu8', 'iu4_32',
            'iu4_64', 'fp8_fp8', 'fp8_bf8', 'bf8_fp8', 'bf8_bf8']
for v in VARIANTS:
    td = os.path.join(D, f'ct_{v}')
    os.makedirs(td, exist_ok=True)
    src = os.path.join(D, f'probe_{v}.cpp')
    rc, out = sh(f"cd {td} && /opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 --save-temps -c {src} -o p.o 2>/dev/null; "
                 f"grep -hoE 'v_swmma[a-z0-9_]*' {td}/*.s 2>/dev/null | sort | uniq -c | tr '\\n' ' '")
    print(f'{v}: {out.strip() if out.strip() else "NO v_swmma IN ASM"}', flush=True)
print('DONE', flush=True)
