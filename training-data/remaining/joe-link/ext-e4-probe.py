# ext-e4-probe.py -- E4 probe: grep SDK headers for wmma wrappers, then
# compile-test candidate WMMA builtin spellings/signatures with the SDK
# clang (compile-only, no GPU run). Definitive: whatever compiles wins.
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SP = (r"D:\YourProject\gpu-driver-research\windows\venv-rocm10"
      r"\Lib\site-packages")
CORE = os.path.join(SP, "_rocm_sdk_core")
CLANG = os.path.join(CORE, "lib", "llvm", "bin", "clang++.exe")
HIPCC = os.path.join(CORE, "bin", "hipcc.exe")
WORK = r"D:\YourProject\moe-arm2\wmma_peak"
os.makedirs(WORK, exist_ok=True)


def log(*a):
    print(*a, flush=True)


def run(cmd, timeout=180, cwd=None):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=timeout, cwd=cwd)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except Exception as e:
        return -1, f"FAILED: {e}"


for exe in (CLANG, HIPCC):
    rc, out = run([exe, "--version"], timeout=60)
    first = out.strip().splitlines()[:2]
    log(f"== {exe} rc={rc}: {first}")

# 1) grep SDK headers for wmma builtin spellings
import glob
log("== header grep for 'wmma_i32' / 'wmma_f32' in SDK include trees:")
seen = set()
for tree in (os.path.join(CORE, "include"),
             os.path.join(CORE, "lib", "llvm", "lib", "clang"),
             os.path.join(SP, "_rocm_sdk_devel", "include"),
             os.path.join(SP, "torch", "include")):
    if not os.path.isdir(tree):
        continue
    for path in glob.glob(os.path.join(tree, "**", "*.h"), recursive=True):
        try:
            with open(path, "r", errors="replace") as f:
                for ln in f:
                    if "wmma_i32_16x16x32" in ln or "wmma_f32_16x16x32" in ln:
                        key = (os.path.basename(path), ln.strip()[:160])
                        if key not in seen:
                            seen.add(key)
                            log(f"   {key[0]}: {key[1]}")
        except Exception:
            pass
    for path in glob.glob(os.path.join(tree, "**", "*.def"), recursive=True):
        log(f"   DEF FILE: {path}")
log(f"   (grep hits: {len(seen)})")

# 2) compile probes
HDR = r"""
#include <hip/hip_runtime.h>
typedef int v2i32 __attribute__((ext_vector_type(2)));
typedef int v4i32 __attribute__((ext_vector_type(4)));
typedef int v8i32 __attribute__((ext_vector_type(8)));
typedef long long v2i64 __attribute__((ext_vector_type(2)));
typedef float v8f32 __attribute__((ext_vector_type(8)));
typedef __fp16 v8f16 __attribute__((ext_vector_type(8)));
"""

CANDS = {
    "ctrl_f16": ("v8f32 d = __builtin_amdgcn_wmma_f32_16x16x16_f16(a16, b16, c);",
                 "v8f16 a16, b16;"),
    "iu4_a": ("v8i32 d = __builtin_amdgcn_wmma_i32_16x16x32_iu4(a2, b2, ci);",
              "v2i32 a2, b2;"),
    "iu4_b": ("v8i32 d = __builtin_amdgcn_wmma_i32_16x16x32_iu4(a2, b2, ci, false);",
              "v2i32 a2, b2;"),
    "iu8_a": ("v8i32 d = __builtin_amdgcn_wmma_i32_16x16x32_iu8(a4, b4, ci);",
              "v4i32 a4, b4;"),
    "iu8_b": ("v8i32 d = __builtin_amdgcn_wmma_i32_16x16x32_iu8(a4, b4, ci, false);",
              "v4i32 a4, b4;"),
    "fp8_a": ("v8f32 d = __builtin_amdgcn_wmma_f32_16x16x32_fp8_fp8(a4, b4, cf);",
              "v4i32 a4, b4;"),
    "fp8_b": ("v8f32 d = __builtin_amdgcn_wmma_f32_16x16x32_fp8_fp8(a64, b64, cf);",
              "v2i64 a64, b64;"),
}

for name, (stmt, decls) in CANDS.items():
    src = (HDR + f"\n__global__ void k_{name}(int *out) {{\n  {decls}\n"
           f"  v8i32 ci = {{}};\n  v8f32 cf = {{}};\n  {stmt}\n"
           f"  if (threadIdx.x == 9999) out[0] = 0;\n}}\n")
    path = os.path.join(WORK, f"probe_{name}.hip")
    with open(path, "w") as f:
        f.write(src)
    obj = os.path.join(WORK, f"probe_{name}.o")
    rc, out = run([HIPCC, "--offload-arch=gfx1201", "-c", path, "-o", obj],
                  timeout=240, cwd=WORK)
    verdict = "COMPILES" if rc == 0 else f"rc={rc}"
    log(f"== probe {name}: {verdict}")
    if rc != 0:
        errs = [ln for ln in out.splitlines() if "error" in ln.lower()]
        for e in errs[:4]:
            log(f"     {e.strip()[:200]}")

log("PROBE DONE")
