#!/usr/bin/env python3
"""INT4 + sparse WMMA claim — recon: (1) grep the ROCm tree for the builtin
names and rocWMMA sparse support; (2) a __has_builtin probe compiled with
the toolchain's clang settles which candidate names exist."""
import subprocess, os
def sh(cmd, t=180):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
    return (r.stdout + r.stderr).strip()
print('--- grep tree ---', flush=True)
print(sh("grep -rln 'wmma_i32_16x16x32_iu4' /opt/rocm/llvm /opt/rocm/include /opt/rocm/lib/clang 2>/dev/null | head -5"), flush=True)
print(sh("grep -rn 'swmma\\|sparse' /opt/rocm/include/rocwmma --include=*.hpp -il 2>/dev/null | head -5; ls /opt/rocm/include/rocwmma 2>/dev/null | head -5"), flush=True)
print(sh("grep -rn 'iu4\\|16x16x32' /opt/rocm/include/rocwmma -r 2>/dev/null | head -6"), flush=True)

probe = r'''
#define P(x) _Pragma("message") x
#define STR2(x) #x
#define CAT(a,b) a##b
#if __has_builtin(__builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12)
#pragma message("HAS wmma_i32_16x16x32_iu4_w32_gfx12")
#else
#pragma message("NO  wmma_i32_16x16x32_iu4_w32_gfx12")
#endif
#if __has_builtin(__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12)
#pragma message("HAS wmma_i32_16x16x16_iu8_w32_gfx12")
#else
#pragma message("NO  wmma_i32_16x16x16_iu8_w32_gfx12")
#endif
#if __has_builtin(__builtin_amdgcn_swmma_f32_16x16x32_f16_w32_gfx12)
#pragma message("HAS swmma_f32_16x16x32_f16_w32_gfx12")
#else
#pragma message("NO  swmma_f32_16x16x32_f16_w32_gfx12")
#endif
#if __has_builtin(__builtin_amdgcn_swmma_f32_16x16x32_bf16_w32_gfx12)
#pragma message("HAS swmma_f32_16x16x32_bf16_w32_gfx12")
#else
#pragma message("NO  swmma_f32_16x16x32_bf16_w32_gfx12")
#endif
#if __has_builtin(__builtin_amdgcn_swmma_i32_16x16x32_iu8_w32_gfx12)
#pragma message("HAS swmma_i32_16x16x32_iu8_w32_gfx12")
#else
#pragma message("NO  swmma_i32_16x16x32_iu8_w32_gfx12")
#endif
#if __has_builtin(__builtin_amdgcn_swmma_i32_16x16x32_iu4_w32_gfx12)
#pragma message("HAS swmma_i32_16x16x32_iu4_w32_gfx12")
#else
#pragma message("NO  swmma_i32_16x16x32_iu4_w32_gfx12")
#endif
#if __has_builtin(__builtin_amdgcn_wmma_f32_16x16x32_f16_sparse_w32_gfx12)
#pragma message("HAS wmma_f32_16x16x32_f16_sparse_w32_gfx12")
#else
#pragma message("NO  wmma_f32_16x16x32_f16_sparse_w32_gfx12")
#endif
int x;
'''
d = os.path.expanduser('~/why-phase')
os.makedirs(d, exist_ok=True)
src = os.path.join(d, 'probe.cpp')
open(src, 'w').write(probe)
print('--- __has_builtin probe (clang, gfx1201) ---', flush=True)
print(sh(f"/opt/rocm/llvm/bin/clang++ -x hip --offload-arch=gfx1201 -target x86_64-linux-gnu -E {src} 2>&1 | grep -E 'HAS|NO ' | head -20", 300), flush=True)
print(sh(f"/opt/rocm/bin/hipcc --offload-arch=gfx1201 -E {src} 2>&1 | grep -E 'HAS|NO |error' | head -20", 300), flush=True)
print('DONE', flush=True)
