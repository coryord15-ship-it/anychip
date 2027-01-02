import subprocess, os
os.nice(10)
def run(cmd, timeout=300):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip(), r.returncode
def show(label, cmd, timeout=300):
    out, rc = run(cmd, timeout)
    print(f"=== {label} rc={rc} ===")
    print(out[:6000])
    return out
show("tree git state", "cd ~/src/rocm-libraries && git rev-parse HEAD && git status --porcelain | head -5; echo clean_check_done")
show("projects ls hipdnn", "ls ~/src/rocm-libraries/projects/ | sort; echo ---; ls -la ~/src/rocm-libraries/projects/hipdnn/ 2>/dev/null || find ~/src/rocm-libraries -maxdepth 3 -iname '*hipdnn*' | head -30")
show("hipdnn tree depth2", "find ~/src/rocm-libraries/projects/hipdnn -maxdepth 2 | sort | head -120")
show("top CMakeLists", "sed -n '1,220p' ~/src/rocm-libraries/projects/hipdnn/CMakeLists.txt")
show("README head", "ls ~/src/rocm-libraries/projects/hipdnn/*.md ~/src/rocm-libraries/projects/hipdnn/**/*.md 2>/dev/null | head; sed -n '1,160p' ~/src/rocm-libraries/projects/hipdnn/README.md 2>/dev/null")
show("find_package deps", "grep -rn 'find_package\\|find_dependency' ~/src/rocm-libraries/projects/hipdnn/CMakeLists.txt ~/src/rocm-libraries/projects/hipdnn/*/CMakeLists.txt ~/src/rocm-libraries/projects/hipdnn/cmake/*.cmake 2>/dev/null | head -60")
show("GPU_TARGETS handling", "grep -rn 'GPU_TARGETS\\|AMDGPU_TARGETS\\|CMAKE_HIP_ARCH' ~/src/rocm-libraries/projects/hipdnn/CMakeLists.txt ~/src/rocm-libraries/projects/hipdnn/cmake/ 2>/dev/null | head -40")
show("subdirs / targets", "grep -rn 'add_subdirectory\\|add_library\\|add_executable' ~/src/rocm-libraries/projects/hipdnn/CMakeLists.txt; echo ---; find ~/src/rocm-libraries/projects/hipdnn -name CMakeLists.txt | sort")
show("tests and samples", "find ~/src/rocm-libraries/projects/hipdnn -type d \\( -iname '*test*' -o -iname '*sample*' -o -iname '*example*' \\) | sort; echo ---; find ~/src/rocm-libraries/projects/hipdnn -iname '*test*' -name '*.cpp' | head -30")
show("plugins", "find ~/src/rocm-libraries/projects/hipdnn -iname '*plugin*' | head -40; grep -rn 'miopen\\|MIOpen' ~/src/rocm-libraries/projects/hipdnn/CMakeLists.txt | head -20")
show("deps on box", "ls /opt/rocm/include/miopen/miopen.h /opt/rocm/lib/libMIOpen.so 2>&1; ls /opt/rocm/lib/cmake/ 2>/dev/null | head -40; which hipcc; /opt/rocm/bin/hipcc --version 2>&1 | head -3; cmake --version | head -1; ls /opt/rocm/include/hipdnn* 2>&1; ls /opt/rocm/lib/libhipdnn* 2>&1")
show("stock hashes", "sha256sum /opt/rocm/lib/libMIOpen.so 2>/dev/null | head -1; ls /opt/rocm/lib/libhip* | head")
print("[done] hipdnn-recon")
import time; print("CAPTURE_HOLD", flush=True); time.sleep(20)
