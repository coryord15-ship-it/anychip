import subprocess
def run(cmd, timeout=300):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout+p.stderr).strip()
    except Exception as e:
        return -1, f"ERR {e}"
rc, err = run("grep -aA12 'offload-arch=gfx1310' ~/src/rocblas-gfx1310-build/CMakeFiles/CMakeError.log 2>/dev/null | head -30; ls ~/src/rocblas-gfx1310-build/CMakeFiles/ 2>/dev/null")
print("CMAKE_ERROR_LOG:\n" + err[:1200], flush=True)
open("/tmp/t.cpp", "w").write("int main(){return 0;}\n")
CXX = "~/rocm-staging-root/bin/amdclang++"
for label, cmd in [
    ("plain", f"{CXX} -xhip --offload-arch=gfx1310 /tmp/t.cpp -o /tmp/t.out"),
    ("env_devlib_dir", f"ROCM_DEVICE_LIB_PATH=~/rocm-staging-root/amdgcn/bitcode {CXX} -xhip --offload-arch=gfx1310 /tmp/t.cpp -o /tmp/t.out"),
    ("env_devlib_parent", f"ROCM_DEVICE_LIB_PATH=~/rocdevlib-staging-install {CXX} -xhip --offload-arch=gfx1310 /tmp/t.cpp -o /tmp/t.out"),
    ("flag_devlib", f"{CXX} -xhip --offload-arch=gfx1310 --rocm-device-lib-path=~/rocm-staging-root/amdgcn/bitcode /tmp/t.cpp -o /tmp/t.out"),
    ("compile_only", f"{CXX} -xhip --offload-arch=gfx1310 -c /tmp/t.cpp -o /tmp/t.o"),
]:
    rc, out = run(cmd)
    print(f"PROBE {label}: rc={rc} :: " + out[-260:], flush=True)
print("DONE_PROBE_WHY", flush=True)
