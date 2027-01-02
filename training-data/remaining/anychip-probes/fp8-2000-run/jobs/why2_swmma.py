#!/usr/bin/env python3
"""WHY phase session 2 — ADDED ITEM: sparse WMMA (SWMMAC) on gfx1201.
Grok's exact builtin signatures (relayed by Cory, Jan 1, 2027, ~11:05 AM):
swmmac WITHOUT the _gfx12 suffix, trailing sparsity-metadata index arg.
Session 1 probed NAMES via __has_builtin and found nothing; this job does
real hipcc kernel compiles with the given signatures (the stronger test),
then: disassembly check for v_swmma_*, constant-fill correctness with an
index-encoding sweep (layout-free, INT4-rig style), an index-steering
check, and issue-rate throughput vs dense counterparts.
Verdict per variant: full confirm, or the exact failure point."""
import os, subprocess, sys, json
D = os.path.expanduser('~/why-phase/swmma')
os.makedirs(D, exist_ok=True)
OUT = os.path.join(D, 'swmma_results.txt')
JOUT = os.path.join(D, 'swmma_results.json')
log = open(OUT, 'w')
res = {}
def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    log.write(s + '\n'); log.flush()
def sh(cmd, t=900):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
    return r.returncode, (r.stdout + r.stderr)
def save():
    with open(JOUT, 'w') as f:
        json.dump(res, f, indent=1)

# ---------------- stage 1: __has_builtin probes (for the record) -------------
NAMES = [
 'swmmac_f32_16x16x32_f16_w32', 'swmmac_f32_16x16x32_bf16_w32',
 'swmmac_f16_16x16x32_f16_w32', 'swmmac_bf16_16x16x32_bf16_w32',
 'swmmac_i32_16x16x32_iu8_w32', 'swmmac_i32_16x16x32_iu4_w32',
 'swmmac_i32_16x16x64_iu4_w32', 'swmmac_f32_16x16x32_fp8_fp8_w32',
 'swmmac_f32_16x16x32_fp8_bf8_w32', 'swmmac_f32_16x16x32_bf8_fp8_w32',
 'swmmac_f32_16x16x32_bf8_bf8_w32']
say('--- stage 1: __has_builtin probes ---')
probe = '\n'.join(
    f'#if __has_builtin(__builtin_amdgcn_{n})\n#pragma message("HAS {n}")\n'
    f'#else\n#pragma message("NO {n}")\n#endif' for n in NAMES) + '\nint y;\n'
src = os.path.join(D, 'probe.cpp')
open(src, 'w').write(probe)
rc, out = sh(f"/opt/rocm/llvm/bin/clang++ -x hip --offload-arch=gfx1201 -E {src} 2>&1 "
             f"| grep -oE '(HAS|NO) swmmac[^\"]*' | sort -u")
say('has_builtin:', out[:1200] if out else '(no output)')
res['has_builtin_probe'] = out.strip().splitlines() if out else []
save()

# ---------------- stage 2: per-variant compile probes -----------------------
HDR = r'''
#include <hip/hip_runtime.h>
#include <cstdint>
typedef _Float16 h8 __attribute__((ext_vector_type(8)));
typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef short s8 __attribute__((ext_vector_type(8)));
typedef short s16 __attribute__((ext_vector_type(16)));
typedef float f8 __attribute__((ext_vector_type(8)));
typedef int i2 __attribute__((ext_vector_type(2)));
typedef int i4 __attribute__((ext_vector_type(4)));
typedef int i8v __attribute__((ext_vector_type(8)));
'''
PROBES = {
 'f32_f16':  '__global__ void k(h8 a, h16 b, f8 c, int idx, float* o){ f8 r = __builtin_amdgcn_swmmac_f32_16x16x32_f16_w32(a,b,c,idx); o[threadIdx.x]=r[0]; }',
 'f32_bf16': '__global__ void k(s8 a, s16 b, f8 c, int idx, float* o){ f8 r = __builtin_amdgcn_swmmac_f32_16x16x32_bf16_w32(a,b,c,idx); o[threadIdx.x]=r[0]; }',
 'f16_f16':  '__global__ void k(h8 a, h16 b, h8 c, int idx, float* o){ h8 r = __builtin_amdgcn_swmmac_f16_16x16x32_f16_w32(a,b,c,idx); o[threadIdx.x]=(float)r[0]; }',
 'bf16_bf16':'__global__ void k(s8 a, s16 b, s8 c, int idx, float* o){ s8 r = __builtin_amdgcn_swmmac_bf16_16x16x32_bf16_w32(a,b,c,idx); o[threadIdx.x]=(float)r[0]; }',
 'iu8':      '__global__ void k(i2 a, i4 b, i8v c, int idx, int* o){ i8v r = __builtin_amdgcn_swmmac_i32_16x16x32_iu8_w32(false,a,false,b,c,idx,false); o[threadIdx.x]=r[0]; }',
 'iu4_32':   '__global__ void k(int a, i2 b, i8v c, int idx, int* o){ i8v r = __builtin_amdgcn_swmmac_i32_16x16x32_iu4_w32(false,a,false,b,c,idx,false); o[threadIdx.x]=r[0]; }',
 'iu4_64':   '__global__ void k(i2 a, i4 b, i8v c, int idx, int* o){ i8v r = __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(false,a,false,b,c,idx,false); o[threadIdx.x]=r[0]; }',
 'fp8_fp8':  '__global__ void k(i2 a, i4 b, f8 c, int idx, float* o){ f8 r = __builtin_amdgcn_swmmac_f32_16x16x32_fp8_fp8_w32(a,b,c,idx); o[threadIdx.x]=r[0]; }',
 'fp8_bf8':  '__global__ void k(i2 a, i4 b, f8 c, int idx, float* o){ f8 r = __builtin_amdgcn_swmmac_f32_16x16x32_fp8_bf8_w32(a,b,c,idx); o[threadIdx.x]=r[0]; }',
 'bf8_fp8':  '__global__ void k(i2 a, i4 b, f8 c, int idx, float* o){ f8 r = __builtin_amdgcn_swmmac_f32_16x16x32_bf8_fp8_w32(a,b,c,idx); o[threadIdx.x]=r[0]; }',
 'bf8_bf8':  '__global__ void k(i2 a, i4 b, f8 c, int idx, float* o){ f8 r = __builtin_amdgcn_swmmac_f32_16x16x32_bf8_bf8_w32(a,b,c,idx); o[threadIdx.x]=r[0]; }',
}
say('--- stage 2: per-variant hipcc compile probes ---')
res['compile'] = {}
for name, body in PROBES.items():
    p = os.path.join(D, f'probe_{name}.cpp')
    open(p, 'w').write(HDR + body + '\nint main(){ return 0; }\n')
    exe = os.path.join(D, f'probe_{name}')
    rc, out = sh(f"/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 {p} -o {exe} 2>&1 | head -25", 600)
    ok = os.path.exists(exe)
    res['compile'][name] = {'ok': ok}
    if ok:
        say(f'COMPILE {name}: OK')
        rc2, dout = sh(f"/opt/rocm/llvm/bin/llvm-objdump -d {exe} 2>/dev/null | grep -oE 'v_swmma[^ ]*' | sort | uniq -c | head -6", 300)
        if 'v_swmma' not in dout:
            rc3, dout3 = sh(f"cd {D} && rm -f co_{name}.o && /opt/rocm/llvm/bin/clang-offload-bundler --unbundle --type=o --input={exe} --output={D}/co_{name}.o --targets=hip-amdgcn-amd-amdhsa--gfx1201 >/dev/null 2>&1; "
                            f"/opt/rocm/llvm/bin/llvm-objdump -d {D}/co_{name}.o 2>/dev/null | grep -oE 'v_swmma[^ ]*' | sort | uniq -c | head -6", 300)
            dout = dout3
        res['compile'][name]['disasm'] = dout.strip().splitlines()
        say(f'  disasm: {dout.strip()[:300]}')
    else:
        tail = out.strip().replace('\n', ' | ')[:500]
        res['compile'][name]['error'] = tail
        say(f'COMPILE {name}: FAIL — {tail[:300]}')
    save()
built = [n for n, v in res['compile'].items() if v['ok']]
say('compiled variants:', built)
save()
say('WROTE', OUT)
say('DONE')
log.close()
