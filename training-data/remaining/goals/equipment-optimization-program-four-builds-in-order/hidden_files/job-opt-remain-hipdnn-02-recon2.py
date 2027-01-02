import subprocess, os
os.nice(10)
def run(cmd, timeout=120):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip(), r.returncode
def show(label, cmd, lim=3500):
    out, rc = run(cmd)
    print(f"=== {label} rc={rc} ===")
    print(out[:lim])
show("git+projects", "cd ~/src/rocm-libraries && git rev-parse HEAD; git status --porcelain | head -3; ls projects/hipdnn/")
show("CMakeLists 1-120", "sed -n '1,120p' ~/src/rocm-libraries/projects/hipdnn/CMakeLists.txt")
show("CMakeLists 120-260", "sed -n '120,260p' ~/src/rocm-libraries/projects/hipdnn/CMakeLists.txt")
show("sub CMakeLists list", "find ~/src/rocm-libraries/projects/hipdnn -name CMakeLists.txt | sort")
show("options", "grep -rn '^option\\|^set(HIPDNN\\|BUILD_' ~/src/rocm-libraries/projects/hipdnn/CMakeLists.txt | head -40")
print("[done] recon2")
import time; print("HOLD", flush=True); time.sleep(20)
