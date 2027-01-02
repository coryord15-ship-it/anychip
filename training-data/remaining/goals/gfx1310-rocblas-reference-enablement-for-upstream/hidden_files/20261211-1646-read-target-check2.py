import subprocess
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
print("=== CMakeLists 60-125:", flush=True)
print(run("sed -n '60,125p' ~/src/rocm-libraries/projects/rocblas/CMakeLists.txt"), flush=True)
print("=== cache paths:", flush=True)
print(run("grep -aiE 'rocm-cmake|ROCM_PATH|PLATFORM_VERSION|CMAKE_PREFIX_PATH' ~/src/rocblas-gfx1310-build/CMakeCache.txt 2>/dev/null | head -10"), flush=True)
print("=== ROCMCheckTargetIds module (first found):", flush=True)
print(run("f=$(find /opt/rocm-7.2.4 ~/rocm-staging-root -name 'ROCMCheckTargetIds.cmake' 2>/dev/null | head -1); echo FILE=$f; sed -n '1,80p' \"$f\""), flush=True)
print("DONE_READ_CHECK2", flush=True)
