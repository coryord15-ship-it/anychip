# ext-e4-probe6.py -- E4 probe round 6: signature discovery for the
# integer gfx12 WMMA builtins. Probe5 showed param 1 is bool (iu4/iu8)
# and fp8_k64 param 3 is short. Try bool-first orderings. Compile-only.
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SP = (r"D:\YourProject\gpu-driver-research\windows\venv-rocm10"
      r"\Lib\site-packages")
CORE = os.path.join(SP, "_rocm_sdk_core")
HIPCC = os.path.join(CORE, "bin", "hipcc.exe")
WORK = r"D:\YourProject\moe-arm2\wmma_peak"
os.makedirs(WORK, exist_ok=True)


def log(*a):
    print(*a, flush=True)


def run(cmd, timeout=240, cwd=None):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=timeout, cwd=cwd)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except Exception as e:
        return -1, f"FAILED: {e}"


HDR = r"""
#include <hip/hip_runtime.h>
typedef int v2i32 __attribute__((ext_vector_type(2)));
typedef int v8i32 __attribute__((ext_vector_type(8)));
typedef float v8f32 __attribute__((ext_vector_type(8)));
"""

IU4 = "__builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12"
IU8 = "__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12"
FP8 = "__builtin_amdgcn_wmma_f32_16x16x64_fp8_fp8"
DECL_I = "v2i32 a, b; v8i32 c = {};"
CANDS = {
    "iu4_v1": (DECL_I, f"v8i32 d = {IU4}(false, false, a, b, c, false);"),
    "iu4_v2": (DECL_I, f"v8i32 d = {IU4}(false, a, b, c, false, false);"),
    "iu4_v3": (DECL_I, f"v8i32 d = {IU4}(false, false, false, a, b, c);"),
    "iu8_v1": (DECL_I, f"v8i32 d = {IU8}(false, false, a, b, c, false);"),
    "iu8_v2": (DECL_I, f"v8i32 d = {IU8}(false, a, b, c, false, false);"),
    "iu8_v3": (DECL_I, f"v8i32 d = {IU8}(false, false, false, a, b, c);"),
    "fp8k64_v1": ("v8i32 a, b; v8f32 c = {};",
                  f"v8f32 d = {FP8}(a, b, (short)0, c, false, false);"),
}

for name, (decls, stmt) in CANDS.items():
    src = (HDR + f"\n__global__ void k_{name}(int *out) {{\n  {decls}\n"
           f"  {stmt}\n  if (threadIdx.x == 9999) out[0] = (int)d[0];\n}}\n")
    path = os.path.join(WORK, f"p6_{name}.hip")
    with open(path, "w") as f:
        f.write(src)
    obj = os.path.join(WORK, f"p6_{name}.o")
    rc, out = run([HIPCC, "--offload-arch=gfx1201", "-O3", "-c", path,
                   "-o", obj], timeout=240, cwd=WORK)
    log(f"== {name}: {'COMPILES' if rc == 0 else 'rc=' + str(rc)}")
    if rc != 0:
        for e in [ln for ln in out.splitlines() if "error" in ln.lower()][:3]:
            log(f"     {e.strip()[:220]}")

log("PROBE6 DONE")
