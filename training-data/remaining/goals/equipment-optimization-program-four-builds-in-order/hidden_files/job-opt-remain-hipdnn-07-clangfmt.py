import subprocess, os
os.nice(10)
def run(cmd, timeout=120):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip()
print(run("ls /opt/rocm/lib/llvm/bin/ 2>/dev/null | grep -i 'clang-format\\|clang-tidy'; ls /opt/rocm/bin | grep -i clang; which clang-format clang-tidy; ls /usr/lib/llvm*/bin/clang-format 2>/dev/null; find /opt/rocm -name 'clang-format' 2>/dev/null | head"))
print("=== CheckToolVersion 100-200 ===")
print(run("sed -n '100,200p' ~/src/rocm-libraries/projects/hipdnn/cmake/CheckToolVersion.cmake"))
print("=== ClangCheck ===")
print(run("sed -n '1,90p' ~/src/rocm-libraries/projects/hipdnn/cmake/ClangCheck.cmake"))
print("[done] clangfmt")
import time; print("HOLD", flush=True); time.sleep(15)
