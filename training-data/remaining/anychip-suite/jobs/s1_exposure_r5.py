import json, os, subprocess, time

OUT = os.path.expanduser("~/battery-out")
WORK = os.path.expanduser("~/battery-out/exposure")
res = {}

def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def sh(cmd, timeout=300, cwd=WORK):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                       timeout=timeout, cwd=cwd)
    return r.returncode, (r.stdout + r.stderr)

beat("rocwmma wmma_impl context around the fp8 call site")
rc, out = sh("sed -n '990,1075p' /opt/rocm/include/rocwmma/internal/wmma_impl.hpp")
res["wmma_impl_context"] = out
print(out[:3500], flush=True)

beat("disassemble fp8sig.o with correct objdump path")
rc, out = sh("/opt/rocm/lib/llvm/bin/clang-offload-bundler --unbundle --type=o "
             "--targets=hip-amdgcn-amd-amdhsa--gfx1201 --input=fp8sig.o --output=dev_fp8.o 2>&1; "
             "/opt/rocm/lib/llvm/bin/llvm-objdump -d dev_fp8.o 2>/dev/null | grep -oE 'v_wmma[a-z0-9_]*' | sort | uniq -c")
res["fp8_disasm"] = out.strip()
print("FP8 DISASM:", out, flush=True)

rc, out = sh("/opt/rocm/lib/llvm/bin/clang-offload-bundler --unbundle --type=o "
             "--targets=hip-amdgcn-amd-amdhsa--gfx1201 --input=call_wmma_f16.o --output=dev_f16.o 2>&1; "
             "/opt/rocm/lib/llvm/bin/llvm-objdump -d dev_f16.o 2>/dev/null | grep -oE 'v_[a-z0-9_]+' | sort -u | head -25")
res["f16_disasm"] = out.strip()
print("F16 DISASM:", out[:600], flush=True)

with open(os.path.join(OUT, "s1_exposure_r5.json"), "w") as f:
    json.dump(res, f, indent=1)
beat("round 5 complete")
