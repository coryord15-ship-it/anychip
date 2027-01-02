#!/usr/bin/env python3
import subprocess
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return f"ERR {e}"
print("BASELINE", run("grep -rn 'HIPCONV_BASELINE_GPU' ~/src/rocm-libraries/projects/miopen/src/hipconv/CMakeLists.txt ~/src/rocm-libraries/projects/miopen/src/hipconv/cmake/*.cmake | head; grep -i 'BASELINE\\|HIP_ARCH' ~/miopen-gfx1010-build/CMakeCache.txt | head; grep -rn 'HIP_ARCHITECTURES' ~/miopen-gfx1010-build/src/hipconv/src/arch/cdna4/CMakeFiles/hipconv_arch_cdna4.dir/*.make ~/miopen-gfx1010-build/src/hipconv/src/arch/cdna4/CMakeFiles/hipconv_arch_cdna4.dir/flags.make 2>/dev/null | head -5; grep -m1 'offload-arch' ~/hollow-libs/miopen-build.log"))
print("CMDCTX", run("grep -B30 'direct_flex_reduce.cpp.o.*Error' ~/hollow-libs/miopen-build.log | grep -m2 'clang++\\|hipcc' | cut -c1-600"))
print("[done] hc5")
