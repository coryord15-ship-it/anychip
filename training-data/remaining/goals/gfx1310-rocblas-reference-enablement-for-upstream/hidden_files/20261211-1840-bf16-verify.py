import subprocess
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
H = "~/rocm-staging-root/include/hip/amd_detail/amd_hip_bf16.h"
print("=== bf16 log wrapper names:", flush=True)
print(run(f"grep -n 'bfloat16.*__ocml_log_f32\\|__ocml_log_f32' {H} | head -4; sed -n '1690,1698p' {H}")[:700], flush=True)
CL = "~/rocm-staging-root/bin/clang++"
code = '#include <hip/hip_runtime.h>\n#include <hip/amd_detail/amd_hip_bf16.h>\n__device__ float g(float x){ return x + 1.0f; }'
print("=== include-only compile gfx1310:", flush=True)
print(run(f"printf '%s' '{code}' > /tmp/bf16inc.hip.cpp && {CL} -x hip --offload-arch=gfx1310 -I~/rocm-staging-root/include -c /tmp/bf16inc.hip.cpp -o /tmp/bf16inc.o 2>&1 | head -4; echo RC=$?")[:400], flush=True)
print("DONE_BF16_VERIFY", flush=True)
