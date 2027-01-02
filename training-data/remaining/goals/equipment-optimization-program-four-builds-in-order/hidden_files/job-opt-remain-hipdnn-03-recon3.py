import subprocess, os
os.nice(10)
def run(cmd, timeout=120):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip(), r.returncode
def show(label, cmd, lim=3000):
    out, rc = run(cmd)
    print(f"=== {label} rc={rc} ===")
    print(out[:lim])
H = os.path.expanduser("~")
# dump full recon to a file for later slicing
run(f"{{ echo '==TOPCMAKE=='; cat ~/src/rocm-libraries/projects/hipdnn/CMakeLists.txt; echo '==BACKEND=='; cat ~/src/rocm-libraries/projects/hipdnn/backend/CMakeLists.txt; echo '==PLUGINS-DIR=='; find ~/src/rocm-libraries/projects/hipdnn -maxdepth 2 -type d | sort; }} > ~/hipdnn-recon-dump.txt 2>&1; wc -l ~/hipdnn-recon-dump.txt")
show("find_package/FetchContent top", "grep -n 'find_package\\|FetchContent\\|find_library' ~/src/rocm-libraries/projects/hipdnn/CMakeLists.txt | head -40")
show("add_subdirectory top", "grep -n 'add_subdirectory' ~/src/rocm-libraries/projects/hipdnn/CMakeLists.txt")
show("GPU_TARGETS anywhere", "grep -rn 'GPU_TARGETS\\|AMDGPU_TARGETS' ~/src/rocm-libraries/projects/hipdnn/CMakeLists.txt ~/src/rocm-libraries/projects/hipdnn/backend/ ~/src/rocm-libraries/projects/hipdnn/plugins/ 2>/dev/null | head -20; echo done")
show("plugins dirs", "ls ~/src/rocm-libraries/projects/hipdnn/; echo ---; ls ~/src/rocm-libraries/projects/hipdnn/plugins 2>/dev/null || echo NO_PLUGINS_DIR; find ~/src/rocm-libraries/projects/hipdnn -maxdepth 1 -type d")
show("miopen refs", "grep -rln 'miopen' ~/src/rocm-libraries/projects/hipdnn --include=CMakeLists.txt | head -15")
show("CMakeLists head 1-60", "sed -n '1,60p' ~/src/rocm-libraries/projects/hipdnn/CMakeLists.txt", 2800)
print("[done] recon3")
import time; print("HOLD", flush=True); time.sleep(20)
