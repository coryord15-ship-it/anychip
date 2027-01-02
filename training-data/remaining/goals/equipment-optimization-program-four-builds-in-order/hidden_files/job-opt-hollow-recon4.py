#!/usr/bin/env python3
import subprocess
def run(c,t=60):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return f"ERR {e}"
print("CACHE", run("find ~/src/rocm-libraries-1010lt/projects/rocblas -maxdepth 2 -name CMakeCache.txt 2>/dev/null | head -3; find ~ -maxdepth 4 -name CMakeCache.txt -path '*rocblas*' 2>/dev/null | head -5"))
for cache in run("find ~ -maxdepth 5 -name CMakeCache.txt 2>/dev/null | grep -i -E 'rocblas|hipblaslt' | head -3").splitlines():
    print("==",cache)
    print(run(f"grep -E 'CMAKE_CXX_COMPILER:|CMAKE_INSTALL_PREFIX|GPU_TARGETS|AMDGPU_TARGETS|CMAKE_BUILD_TYPE|CMAKE_PREFIX_PATH|CMAKE_HIP' {cache} 2>/dev/null")[:1200])
print("ROCRAND_OPTS", run("grep -n '^option\\|option(' ~/src/rocm-libraries/projects/rocrand/CMakeLists.txt | head -30; grep -rn 'find_package' ~/src/rocm-libraries/projects/rocrand/CMakeLists.txt | head -20"))
print("SPARSE_OPTS", run("grep -n 'option(' ~/src/rocm-libraries/projects/rocsparse/CMakeLists.txt | head -30"))
print("HIPSOLVER_OPTS", run("grep -n 'option(' ~/src/rocm-libraries/projects/hipsolver/CMakeLists.txt | head -30; grep -rn 'find_package' ~/src/rocm-libraries/projects/hipsolver/CMakeLists.txt | head"))
print("MIOPEN_PROJ", run("ls ~/src/rocm-libraries/projects/miopen 2>/dev/null | head; ls ~/src/rocm-libraries/projects/rocsolver/CMakeLists.txt && grep -n 'option(' ~/src/rocm-libraries/projects/rocsolver/CMakeLists.txt | head -20"))
print("[done] recon4")
