import subprocess, time
def run(c,timeout=300):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout); return (r.stdout+r.stderr).strip()
S="~/src/AMDMIGraphX"
print(run(f"sed -n '1100,1145p' {S}/src/targets/gpu/mlir.cpp; echo ---IFDEF-MAP---; grep -n '#ifdef MIGRAPHX_MLIR\\|#ifndef MIGRAPHX_MLIR\\|#else\\|#endif' {S}/src/targets/gpu/mlir.cpp | head -20; echo ---JIT---; sed -n '195,230p' {S}/src/targets/gpu/jit/mlir.cpp; grep -n '#ifdef\\|#else\\|#endif' {S}/src/targets/gpu/jit/mlir.cpp | head; echo ---OBJ---; nm ~/migraphx-build2/src/targets/gpu/CMakeFiles/migraphx_gpu.dir/mlir.cpp.o | grep -i fusible; nm ~/migraphx-build2/src/targets/gpu/CMakeFiles/migraphx_gpu.dir/jit/mlir.cpp.o 2>/dev/null | grep -i fusible; find ~/migraphx-build2 -name 'mlir.cpp.o' | head"))
print("[done] fusible2")
print("HOLD",flush=True); time.sleep(15)
