#!/usr/bin/env python3
import subprocess
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return f"ERR {e}"
print(run("grep -rn 'cdna4\\|hipconv_arch' ~/src/rocm-libraries/projects/miopen/src/hipconv/CMakeLists.txt ~/src/rocm-libraries/projects/miopen/src/hipconv/src/CMakeLists.txt 2>/dev/null | head -30; find ~/src/rocm-libraries/projects/miopen/src/hipconv -name 'CMakeLists.txt' | head; grep -rn 'GPU_TARGETS\\|gfx950\\|cdna' ~/src/rocm-libraries/projects/miopen/src/hipconv/src/arch/CMakeLists.txt 2>/dev/null | head -20"))
print("ERRCTX", run("grep -m4 -B4 'error:' ~/hollow-libs/miopen-build.log | head -40; grep -c 'error:' ~/hollow-libs/miopen-build.log"))
print("[done] miopen-hc")
