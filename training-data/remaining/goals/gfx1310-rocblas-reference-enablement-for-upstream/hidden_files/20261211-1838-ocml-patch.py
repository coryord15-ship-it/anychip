import subprocess
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
patch = r'''
FILES = ["~/llvm-staging-install/lib/clang/24/include/__clang_hip_libdevice_declares.h",
         "~/src/llvm-project-staging/clang/lib/Headers/__clang_hip_libdevice_declares.h"]
ANCHOR = "__device__ __attribute__((pure)) float __ocml_log1p_f32(float);"
ADD = ["__device__ __attribute__((pure)) float __ocml_exp10_f32(float);",
       "__device__ __attribute__((pure)) float __ocml_log_f32(float);",
       "__device__ __attribute__((pure)) float __ocml_log10_f32(float);",
       "__device__ __attribute__((pure)) float __ocml_log2_f32(float);"]
for p in FILES:
    try:
        s = open(p).read()
    except Exception as e:
        print(p, "OPEN FAIL", e); continue
    if "__ocml_log_f32" in s:
        print(p, "already declares log_f32"); continue
    if ANCHOR not in s:
        print(p, "ANCHOR MISS"); continue
    s = s.replace(ANCHOR, ANCHOR + "\n" + "\n".join(ADD), 1)
    open(p, "w").write(s)
    print(p, "PATCHED")
'''
print(run("python3 << 'PYEOF'\n" + patch + "\nPYEOF", timeout=60)[:500], flush=True)
CL = "~/rocm-staging-root/bin/clang++"
code = '#include <hip/hip_runtime.h>\n#include <hip/amd_detail/amd_hip_bf16.h>\n__device__ float f(__hip_bfloat16 h){ return __bfloat162float(__log_bf16(h)) + __bfloat162float(__log10_bf16(h)); }'
print("=== bf16 log compile test gfx1310:", flush=True)
print(run(f"printf '%s' '{code}' > /tmp/bf16test.hip.cpp && {CL} -x hip --offload-arch=gfx1310 -I~/rocm-staging-root/include -c /tmp/bf16test.hip.cpp -o /tmp/bf16test.o 2>&1 | head -5; echo RC=$?")[:500], flush=True)
print("DONE_OCML_PATCH", flush=True)
