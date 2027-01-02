import subprocess, time
def run(c,timeout=300):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout); return (r.stdout+r.stderr).strip()
S="~/src/AMDMIGraphX"
print(run(f"grep -rn 'is_module_fusible' {S}/src/ | head -10; echo ---CTX---; grep -n -B4 -A12 'is_module_fusible' {S}/src/targets/gpu/fuse_mlir.cpp | head -50; echo ---NM---; nm -D --undefined-only ~/migraphx-gfx1010-install/lib/migraphx/lib/libmigraphx_gpu.so 2>/dev/null | grep -i fusible; nm ~/migraphx-build2/src/targets/gpu/CMakeFiles/migraphx_gpu.dir/fuse_mlir.cpp.o 2>/dev/null | grep -i fusible"))
print("[done] fusible-diag")
print("HOLD",flush=True); time.sleep(15)
