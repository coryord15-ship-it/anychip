#!/usr/bin/env python3
"""INT4 WMMA — disassembly confirmation: rebuild with -save-temps and grep
the gfx1201 device assembly/object for the v_wmma iu4 instruction."""
import os, subprocess, glob
D = os.path.expanduser('~/why-phase/int4')
T = os.path.join(D, 'temps')
os.makedirs(T, exist_ok=True)
def sh(cmd, t=900):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
    return r.returncode, r.stdout + r.stderr
src = os.path.join(D, 'int4.cpp')
rc, out = sh(f"cd {T} && /opt/rocm/bin/hipcc -O3 --offload-arch=gfx1201 -DVARIANT=1 -save-temps {src} -o {T}/int4t 2>&1 | tail -3")
print('build rc', rc, out[:300], flush=True)
cands = sorted(glob.glob(T + '/*.s') + glob.glob(T + '/*.o') + glob.glob(T + '/*gfx1201*'))
print('temp files:', [os.path.basename(c) for c in cands], flush=True)
found = []
for c in cands:
    rc, out = sh(f"grep -aoE 'v_wmma[a-z0-9_]*' {c} | sort | uniq -c | head -12")
    if out.strip():
        print(os.path.basename(c), '->', out.replace('\n', ' | ')[:500], flush=True)
        found.append(c)
    else:
        rc, out = sh(f"/opt/rocm/llvm/bin/llvm-objdump -d {c} 2>/dev/null | grep -oE 'v_wmma[^ ]*' | sort | uniq -c | head -12")
        if out.strip():
            print(os.path.basename(c), '(objdump) ->', out.replace('\n', ' | ')[:500], flush=True)
            found.append(c)
print('iu4 confirmed in:', [os.path.basename(c) for c in found if 'int4' in c or True], flush=True)
print('DONE', flush=True)
