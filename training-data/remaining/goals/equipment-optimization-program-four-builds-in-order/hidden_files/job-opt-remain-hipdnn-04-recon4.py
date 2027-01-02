import subprocess, os
os.nice(10)
def run(cmd, timeout=120):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip(), r.returncode
def show(label, cmd, lim=3000):
    out, rc = run(cmd)
    print(f"=== {label} rc={rc} ===")
    print(out[:lim])
show("presets", "cat ~/src/rocm-libraries/projects/hipdnn/CMakePresets.json 2>/dev/null | head -80")
show("cmake dir + deps fetch", "ls ~/src/rocm-libraries/projects/hipdnn/cmake/; grep -rln 'FetchContent' ~/src/rocm-libraries/projects/hipdnn/cmake/ ~/src/rocm-libraries/projects/hipdnn/*/CMakeLists.txt 2>/dev/null | head")
show("deps installed?", "ls /usr/include/spdlog /usr/include/nlohmann /usr/include/flatbuffers /usr/include/gtest 2>&1 | head -12; ls /opt/rocm/include/spdlog /opt/rocm/include/nlohmann 2>&1 | head -4; find / -maxdepth 6 -name 'spdlog' -type d 2>/dev/null | grep -v proc | head -5")
show("example plugin tree", "find ~/src/rocm-libraries/projects/hipdnn/samples/example_engine_plugin -type f | sort | head -50")
show("samples list", "ls ~/src/rocm-libraries/projects/hipdnn/samples/; sed -n '1,60p' ~/src/rocm-libraries/projects/hipdnn/samples/CMakeLists.txt")
show("net check", "timeout 15 curl -sI https://github.com 2>&1 | head -3; echo curl_rc=$?")
print("[done] recon4")
import time; print("HOLD", flush=True); time.sleep(20)
