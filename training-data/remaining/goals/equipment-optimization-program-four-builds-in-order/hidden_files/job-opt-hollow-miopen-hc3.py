#!/usr/bin/env python3
import subprocess
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return f"ERR {e}"
print("STANDIN", run("grep -rn 'hipconv_set_stand_in_offload' ~/src/rocm-libraries/projects/miopen/src/hipconv/cmake/*.cmake ~/src/rocm-libraries/projects/miopen/src/hipconv/CMakeLists.txt | head -5; sed -n '1,120p' ~/src/rocm-libraries/projects/miopen/src/hipconv/cmake/stand_in.cmake 2>/dev/null || grep -rln 'stand_in' ~/src/rocm-libraries/projects/miopen/src/hipconv/ | head"))
print("CDNA4_CMAKE", run("cat ~/src/rocm-libraries/projects/miopen/src/arch/cdna4/CMakeLists.txt 2>/dev/null | head -40; cat ~/src/rocm-libraries/projects/miopen/src/hipconv/src/arch/cdna4/CMakeLists.txt | head -40; ls ~/src/rocm-libraries/projects/miopen/src/hipconv/src/arch/"))
print("[done] hc3")
