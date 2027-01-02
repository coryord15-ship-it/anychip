import subprocess, os
os.nice(10)
def run(cmd, timeout=300):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip(), r.returncode
def show(label, cmd, timeout=300):
    out, rc = run(cmd, timeout)
    print(f"=== {label} rc={rc} ==="); print(out[:5500]); return out
S="~/src/rocshmem"
show("README lines 1-70", f"sed -n '1,70p' {S}/README.md")
show("deps section", f"grep -n 'Building the Dependencies' {S}/README.md; awk '/## Building the Dependencies/,/## Requirements/' {S}/README.md | head -120")
show("GPU targets in CMake", f"grep -n 'GPU_TARGETS\\|AMDGPU\\|gfx\\|CMAKE_HIP_ARCH\\|find_package' {S}/CMakeLists.txt | head -50")
show("examples + tests", f"ls {S}/examples/; echo ---TESTS---; ls {S}/tests/ 2>/dev/null | head -30; ls {S}/tests/functional_tests 2>/dev/null | head -30")
print("[done] rocshmem-04")
import time; print("CAPTURE_HOLD", flush=True); time.sleep(20)
