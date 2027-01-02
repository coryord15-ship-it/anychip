import subprocess, time
def run(c,timeout=300):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout); return (r.stdout+r.stderr).strip()
S="~/src/AMDMIGraphX"
print(run(f"grep -E 'MIGRAPHX_ENABLE_MLIR|CMAKE_CXX_FLAGS:' ~/migraphx-build/CMakeCache.txt; echo ---MLIRSRC---; grep -n 'mlir' {S}/src/targets/gpu/CMakeLists.txt | head; sed -n '25,45p' {S}/src/targets/gpu/mlir.cpp; echo ---ONNXFLAGS---; grep -A4 'build src/onnx/CMakeFiles/migraphx_onnx.dir/broadcast_qdq.cpp.o' ~/migraphx-build/build.ninja | grep FLAGS | head -c 400; echo; sed -n '45,80p' {S}/src/onnx/CMakeLists.txt"))
print("[done] diag2")
print("HOLD",flush=True); time.sleep(15)
