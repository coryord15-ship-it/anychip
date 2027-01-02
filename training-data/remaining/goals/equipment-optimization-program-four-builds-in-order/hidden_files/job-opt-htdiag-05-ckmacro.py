#!/usr/bin/env python3
import os, subprocess
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(s): print(f"[hb] {s}", flush=True)
def run(cmd, timeout=300):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash")
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -9, f"ERR {ex}"
hb("ck.hpp macro conditions lines 55-100")
rc,o=run("sed -n '55,100p' /opt/rocm/include/ck/ck.hpp")
out(o[-3000:])
hb("common_header include chain")
rc,o=run("grep -n 'include' /opt/rocm/include/ck/utility/common_header.hpp | head -45; echo ===; grep -rn 'amd_buffer_addressing_builtins' /opt/rocm/include/ck/utility/*.hpp | head -5; echo ===GUARD===; sed -n '1,35p' /opt/rocm/include/ck/utility/amd_buffer_addressing_builtins.hpp")
out(o[-3500:])
hb("tree identity + hiptensor cmake (tight)")
rc,o=run("git -C ~/src/rocm-libraries rev-parse HEAD; grep -n -E 'gfx|GPU_TARGETS|AMDGPU' ~/src/rocm-libraries/projects/hiptensor/CMakeLists.txt | head -20; echo ===CKDEP===; grep -rn -i -E 'composable_kernel|find_package\\(ck' ~/src/rocm-libraries/projects/hiptensor/CMakeLists.txt ~/src/rocm-libraries/projects/hiptensor/cmake/*.cmake 2>/dev/null | head -12")
out(o[-2500:])
hb("installed CK cmake package + version")
rc,o=run("ls /opt/rocm/lib/cmake/ | grep -i -E 'composable|^ck'; echo ===; cat /opt/rocm/lib/cmake/composable_kernel/composable_kernel-config-version.cmake 2>/dev/null | grep -i -E 'PACKAGE_VERSION|VERSION' | head -4; grep -rn 'PACKAGE_VERSION' /opt/rocm/lib/cmake/composable_kernel/*.cmake 2>/dev/null | head -3; echo ===TREE_CK_VER===; grep -rn -E 'VERSION' ~/src/rocm-libraries/projects/composablekernel/Config.cmake.in 2>/dev/null | head -3; grep -rn 'composable_kernel_VERSION|CK_VERSION' ~/src/rocm-libraries/projects/composablekernel/CMakeLists.txt | head -5")
out(o[-2000:])
out("[done] htdiag-ckmacro")
