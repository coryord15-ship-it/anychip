import subprocess
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout+p.stderr).strip()
    except Exception as e:
        return -1, f"ERR {e}"
B = "~/src/llvm-staging-build/bin"
rc, v = run(f"{B}/clang --version | head -2")
print("CLANG:\n" + v[:250], flush=True)
rc, t = run(f"{B}/llc --version | grep -i 1310")
print("LLC_GFX1310: " + (t if t else "(not in llc list!)"), flush=True)
rc, o = run(f"printf 'define amdgpu_kernel void @k() {{ ret void }}' | {B}/llc -march=amdgcn -mcpu=gfx1310 -filetype=obj -o /tmp/k1310.o - && ls -la /tmp/k1310.o && echo LLC_ASM_OK")
print("LLC_TEST: " + o[-200:], flush=True)
open("/tmp/k.cl", "w").write("__kernel void k(__global float* a){ a[get_global_id(0)] = 1.0f; }\n")
rc, o = run(f"{B}/clang -target amdgcn-amd-amdhsa -mcpu=gfx1310 -x cl -cl-std=CL2.0 -nogpulib -nogpuinc -c /tmp/k.cl -o /tmp/k1310.cl.o 2>&1 | head -5; ls -la /tmp/k1310.cl.o 2>/dev/null")
print("CLANG_KERNEL_TEST rc=%d:\n" % rc + o[-300:], flush=True)
print("DONE_LLVM_VERIFY", flush=True)
