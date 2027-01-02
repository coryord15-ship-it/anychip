# ext-e4-probe5.py -- E4 probe round 5: integer WMMA builtins expect 6+
# args (probe4). Try the (a, b, c, bool, bool, bool) forms. Compile-only.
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

B = "__builtin_amdgcn_wmma"
CANDS = {
    "iu4_k32_6b": (
        "v2i32 a, b; v8i32 c = {};",
        f"v8i32 d = {B}_i32_16x16x32_iu4_w32_gfx12(a, b, c, false, false, false);"),
    "iu8_k16_6b": (
        "v2i32 a, b; v8i32 c = {};",
        f"v8i32 d = {B}_i32_16x16x16_iu8_w32_gfx12(a, b, c, false, false, false);"),
    "fp8_k64_6b": (
        "v8i32 a, b; v8f32 c = {};",
        f"v8f32 d = {B}_f32_16x16x64_fp8_fp8(a, b, c, false, false, false);"),
    "fp8_k64_6i": (
        "v8i32 a, b; v8f32 c = {};",
        f"v8f32 d = {B}_f32_16x16x64_fp8_fp8(a, b, c, 0, 0, 0);"),
    "iu8_k64_7b": (
        "v8i32 a, b; v8i32 c = {};",
        f"v8i32 d = {B}_i32_16x16x64_iu8(a, b, c, false, false, false, false);"),
    "iu8_k64_8b": (
        "v8i32 a, b; v8i32 c = {};",
        f"v8i32 d = {B}_i32_16x16x64_iu8(a, b, c, false, false, false, false, false);"),
}

for name, (decls, stmt) in CANDS.items():
    src = (HDR + f"\n__global__ void k_{name}(int *out) {{\n  {decls}\n"
           f"  {stmt}\n  if (threadIdx.x == 9999) out[0] = (int)d[0];\n}}\n")
    path = os.path.join(WORK, f"p5_{name}.hip")
    with open(path, "w") as f:
        f.write(src)
    obj = os.path.join(WORK, f"p5_{name}.o")
    rc, out = run([HIPCC, "--offload-arch=gfx1201", "-O3", "-c", path,
                   "-o", obj], timeout=240, cwd=WORK)
    log(f"== {name}: {'COMPILES' if rc == 0 else 'rc=' + str(rc)}")
    if rc != 0:
        for e in [ln for ln in out.splitlines() if "error" in ln.lower()][:3]:
            log(f"     {e.strip()[:200]}")

log("PROBE5 DONE")
