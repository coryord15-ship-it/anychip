#!/usr/bin/env python3
import subprocess
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return f"ERR {e}"
print("MONO", run("ls ~/src/rocm-libraries/projects/miopen | head -30; grep -n 'option(' ~/src/rocm-libraries/projects/miopen/CMakeLists.txt | head -30"))
print("DEPS", run("which sqlite3; ls /usr/include/sqlite3.h /usr/include/boost/version.hpp 2>/dev/null; dpkg -l | grep -i -E 'sqlite|boost|half|eigen' | head; ls ~/src/rocm-libraries/projects/miopen/cmake/ | head -20; grep -rn 'find_package' ~/src/rocm-libraries/projects/miopen/CMakeLists.txt | head -20"))
print("SIZE", run("du -sh ~/src/rocm-libraries/projects/miopen; grep -rn 'MIOPEN_GPU_ARCH\\|GPU_TARGETS\\|AMDGPU_TARGETS' ~/src/rocm-libraries/projects/miopen/CMakeLists.txt | head"))
print("[done] miopen-recon")
