import subprocess, time, os
try: os.nice(10)
except: pass
def run(c,timeout=300):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout); return (r.stdout+r.stderr).strip()
S="~/src/AMDMIGraphX"
print(run(f"sed -n '300,395p' {S}/CMakeLists.txt"))
print("=== MLIR option ===")
print(run(f"grep -rn 'MIGRAPHX_USE_MLIR\\|MIGRAPHX_ENABLE_MLIR' {S}/CMakeLists.txt {S}/src/CMakeLists.txt {S}/cmake/*.cmake 2>/dev/null | head -15; grep -rn 'option(MIGRAPHX' {S}/CMakeLists.txt"))
print("=== onnx src deps ===")
print(run(f"ls {S}/src/onnx/ | head; grep -rn 'protobuf\\|onnx' {S}/src/onnx/CMakeLists.txt | head -15; grep -rn 'find_package' {S}/src/CMakeLists.txt {S}/src/targets/gpu/CMakeLists.txt {S}/src/onnx/CMakeLists.txt 2>/dev/null | head -20"))
print("=== locate deps on box ===")
print(run("find /usr /opt/rocm -name 'half.hpp' 2>/dev/null | head -3; find /usr /opt/rocm -name 'json.hpp' -path '*nlohmann*' 2>/dev/null | head -3; find /usr /opt/rocm -iname '*pybind11*' -maxdepth 6 2>/dev/null | head -3; ls /usr/lib/x86_64-linux-gnu/libsqlite3* /usr/include/sqlite3.h 2>&1; ls /usr/lib/x86_64-linux-gnu/libprotobuf* 2>&1 | head -3; ls /usr/local/lib/cmake/ 2>/dev/null; pip3 list 2>/dev/null | grep -iE 'rbuild|onnx|protobuf'; which rbuild; ls /opt/rocm/include/onnx 2>/dev/null | head -5; find / -maxdepth 4 -name 'rbuild*' 2>/dev/null | head -3"))
print("[done] recon2")
print("HOLD",flush=True); time.sleep(15)
