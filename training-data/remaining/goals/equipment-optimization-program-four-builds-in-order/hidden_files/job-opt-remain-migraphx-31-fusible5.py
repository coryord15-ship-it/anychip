import subprocess, time, os
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def run(c,timeout=3300):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout); return r.returncode,(r.stdout+r.stderr).strip()
PATCH=r'''
f="~/src/AMDMIGraphX/src/targets/gpu/mlir.cpp"
s=open(f).read()
add=""
if "void dump_mlir_to_file(module, const std::vector<shape>&, const fs::path&)" not in s:
    add+="void dump_mlir_to_file(module, const std::vector<shape>&, const fs::path&) {}\n"
if "void dump_mlir_to_mxr(module, const std::vector<instruction_ref>&, const fs::path&)" not in s:
    add+="void dump_mlir_to_mxr(module, const std::vector<instruction_ref>&, const fs::path&) {}\n"
if add:
    idx=s.find("bool is_module_fusible(const module&, const context&, const value&) { return false; }")
    assert idx>0
    s=s[:idx]+add+s[idx:]; open(f,"w").write(s); print("STUBS3_ADDED:", add)
else: print("STUBS3_PRESENT")
'''
open("/tmp/patch4.py","w").write(PATCH); rc,o=run("python3 /tmp/patch4.py; grep -n 'dump_mlir_to' ~/src/AMDMIGraphX/src/targets/gpu/include/migraphx/gpu/mlir.hpp"); print(o[-900:])
rc,o=run("cd ~/migraphx-build2 && timeout 2400 ninja -j8 > ~/migraphx-build-b5.log 2>&1; echo BUILD_B5_RC=$?; grep 'error:' ~/migraphx-build-b5.log | head -4; ninja install > ~/migraphx-install5.log 2>&1; echo INSTALL5_RC=$?; LD_LIBRARY_PATH=~/migraphx-gfx1010-install/lib/migraphx/lib:~/migraphx-deps/install/lib:/opt/rocm/lib ldd -r ~/migraphx-gfx1010-install/lib/migraphx/lib/libmigraphx_gpu.so 2>&1 | grep -c 'undefined symbol'",timeout=2800)
print(o[-1200:])
for name,model,x,ref in [("RELU","relu.onnx","X_relu.npy","ref_relu.npy"),("CHAIN","chain.onnx","X_chain.npy","ref_chain.npy")]:
    rc,o=run(f"cd ~/migraphx-grade && timeout 600 ./harness2 {model} {x} {ref} 2>&1; echo RUN_RC=$?",timeout=700)
    print(f"=== GRADE {name} ===\n", o[-2000:])
print("[done] fusible5")
print("HOLD",flush=True); time.sleep(15)
