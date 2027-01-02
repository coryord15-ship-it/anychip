import subprocess, time, os
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def run(c,timeout=300):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout); return (r.stdout+r.stderr).strip()
S="~/src/AMDMIGraphX"
print(run(f"cd {S} && git log -1 --format='HEAD %H %cs' && cat version.txt 2>/dev/null; ls; echo ---CMAKE-OPTS---; grep -nE 'option\\(|AMDGPU_TARGETS|GPU_TARGETS|MIGRAPHX_' CMakeLists.txt | head -60"))
print("=== deps files ===")
print(run(f"ls {S}/tools/ {S}/cmake/ 2>/dev/null; echo ---; cat {S}/rbuild.ini 2>/dev/null | head -40; ls {S}/*.ini {S}/*.txt {S}/*.md 2>/dev/null | head; echo ---REQUIREMENTS---; cat {S}/requirements.txt 2>/dev/null; cat {S}/tools/requirements*.txt 2>/dev/null | head -30"))
print("=== find_package ===")
print(run(f"grep -rhoE 'find_package\\([A-Za-z0-9_]+' {S}/CMakeLists.txt {S}/cmake/ {S}/src/CMakeLists.txt 2>/dev/null | sort -u; echo ---DEPS-CMAKE---; ls {S}/cmake/*[Dd]ep* 2>/dev/null; grep -rn 'half\\|msgpack\\|nlohmann\\|rapidjson\\|protobuf\\|sqlite' {S}/cmake/Dependencies.cmake 2>/dev/null | head -30"))
print("=== box has ===")
print(run("for p in half-dev rapidjson-dev msgpack nlohmann-json3-dev protobuf-compiler libprotobuf-dev libsqlite3-dev libboost-all-dev libeigen3-dev pybind11-dev; do dpkg -l $p 2>/dev/null | grep '^ii' | awk '{print $2, $3}'; done; echo ---cmake-pkgs---; ls /usr/lib/x86_64-linux-gnu/cmake/ 2>/dev/null | head -40; ls /opt/rocm/lib/cmake/ | head -30; which protoc; python3 -c 'import onnx; print(onnx.__version__)' 2>&1 | head -1; ls ~/hipblaslt-gfx1010-install 2>/dev/null | head -3; df -h /home | tail -1; nproc; free -g | head -2"))
print("=== driver / tools in source ===")
print(run(f"ls {S}/src/driver/ 2>/dev/null | head -20; ls {S}/src/targets/ 2>/dev/null; grep -rn 'GPU_TARGETS\\|AMDGPU_TARGETS' {S}/src/targets/gpu/CMakeLists.txt 2>/dev/null | head -10; grep -rn 'rocm_check_target_ids\\|SUPPORTED' {S}/CMakeLists.txt | head -5"))
print("[done] recon")
print("HOLD",flush=True); time.sleep(15)
