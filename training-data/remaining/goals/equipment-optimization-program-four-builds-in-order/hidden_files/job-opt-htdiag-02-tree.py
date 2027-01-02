#!/usr/bin/env python3
import os, subprocess
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(s): print(f"[hb] {s}", flush=True)
def run(cmd, timeout=600):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash")
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -9, f"ERR {ex}"

hb("pinned tree identity")
rc,o=run("git -C ~/src/rocm-libraries rev-parse HEAD 2>&1; ls ~/src/rocm-libraries/projects/ | tr '\n' ' '; echo; ls ~/src/rocm-libraries/projects/hiptensor | head -30")
out(o[-1800:])
hb("hiptensor CMake arch mentions")
rc,o=run("grep -rn -E 'gfx[0-9]+|GPU_TARGETS|AMDGPU_TARGETS|CMAKE_HIP_ARCHITECTURES' ~/src/rocm-libraries/projects/hiptensor/CMakeLists.txt ~/src/rocm-libraries/projects/hiptensor/cmake/ 2>/dev/null | head -40")
out(o[-3000:])
hb("hiptensor CK dependency declaration")
rc,o=run("grep -rn -i -E 'composable|find_package\\(ck|ck::|composablekernel' ~/src/rocm-libraries/projects/hiptensor/CMakeLists.txt ~/src/rocm-libraries/projects/hiptensor/cmake/*.cmake 2>/dev/null | head -30; echo ===; ls ~/src/rocm-libraries/projects/hiptensor/library/src/CMakeLists.txt 2>/dev/null && grep -n -i -E 'ck|composable' ~/src/rocm-libraries/projects/hiptensor/library/src/CMakeLists.txt | head -15")
out(o[-2500:])
hb("installed CK identity")
rc,o=run("ls /opt/rocm/include/ck/ 2>/dev/null | head; echo ===; grep -rn -E 'CK_VERSION|#define CK_' /opt/rocm/include/ck/ck.hpp /opt/rocm/include/ck/config.h /opt/rocm/include/ck/version.h 2>/dev/null | head -10; echo ===; ls /opt/rocm/lib/cmake/ 2>/dev/null | grep -i -E 'ck|composable'; ls /opt/rocm/lib/cmake/composable_kernel/ 2>/dev/null | head; grep -rn 'VERSION' /opt/rocm/lib/cmake/composable_kernel/composable_kernel-config-version.cmake 2>/dev/null | head -3")
out(o[-2500:])
hb("the failing CK header, lines 1-80 + macro definition search")
rc,o=run("sed -n '1,80p' /opt/rocm/include/ck/utility/amd_buffer_addressing_builtins.hpp 2>/dev/null | head -85; echo ===DEF===; grep -rn 'CK_BUFFER_RESOURCE_3RD_DWORD' /opt/rocm/include/ 2>/dev/null | head -10")
out(o[-4500:])
hb("CK target lists in pinned tree: gfx coverage")
rc,o=run("ls ~/src/rocm-libraries/projects/composablekernel 2>/dev/null | head -20; echo ===; grep -rn -E 'gfx1201|gfx1010|gfx1036' ~/src/rocm-libraries/projects/composablekernel/CMakeLists.txt ~/src/rocm-libraries/projects/composablekernel/cmake/*.cmake 2>/dev/null | head -25")
out(o[-3000:])
hb("CK supported-targets files in pinned tree")
rc,o=run("grep -rln 'gfx942' ~/src/rocm-libraries/projects/composablekernel/cmake/ ~/src/rocm-libraries/projects/composablekernel/CMakeLists.txt 2>/dev/null | head; echo ===; grep -rn -E 'SUPPORTED|TARGETS.*gfx|gfx.*TARGETS' ~/src/rocm-libraries/projects/composablekernel/CMakeLists.txt 2>/dev/null | head -15")
out(o[-2500:])
hb("build5 hiptensor build log: first error + failing TU + include path")
rc,o=run("ls -la ~/sweep/hiptensor-build*.log 2>/dev/null; grep -n -m3 -E 'error:' ~/sweep/hiptensor-build.log 2>/dev/null; echo ===CTX===; grep -n -B8 -m1 'CK_BUFFER_RESOURCE_3RD_DWORD' ~/sweep/hiptensor-build.log 2>/dev/null | head -40")
out(o[-4000:])
out("[done] htdiag-tree")
