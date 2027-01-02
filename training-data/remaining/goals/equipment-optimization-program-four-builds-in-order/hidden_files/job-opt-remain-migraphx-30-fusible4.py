import subprocess, time, os
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def run(c,timeout=3300):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout); return r.returncode,(r.stdout+r.stderr).strip()
rc,o=run("LD_LIBRARY_PATH=~/migraphx-gfx1010-install/lib/migraphx/lib:~/migraphx-deps/install/lib:/opt/rocm/lib ldd -r ~/migraphx-gfx1010-install/lib/migraphx/lib/libmigraphx_gpu.so 2>&1 | grep 'undefined symbol' | sed 's/.*undefined symbol: //' | sort -u | head -20; echo ---DEMANGLED---; LD_LIBRARY_PATH=~/migraphx-gfx1010-install/lib/migraphx/lib:~/migraphx-deps/install/lib:/opt/rocm/lib ldd -r ~/migraphx-gfx1010-install/lib/migraphx/lib/libmigraphx_gpu.so 2>&1 | grep 'undefined symbol' | sed 's/.*undefined symbol: //' | sort -u | c++filt | head -20",timeout=300)
print("UNDEF", o[-2500:])
PATCH=r'''
f="~/src/AMDMIGraphX/src/targets/gpu/mlir.cpp"
s=open(f).read()
if "void adjust_param_shapes(module&, const std::vector<shape>&)" not in s:
    idx=s.find("bool is_module_fusible(const module&, const context&, const value&) { return false; }")
    assert idx>0
    s=s[:idx]+ "void adjust_param_shapes(module&, const std::vector<shape>&) {}\n" + s[idx:]
    open(f,"w").write(s); print("STUB2_ADDED")
else: print("STUB2_PRESENT")
'''
open("/tmp/patch3.py","w").write(PATCH); rc,o=run("python3 /tmp/patch3.py"); print(o[-300:])
rc,o=run("cd ~/migraphx-build2 && timeout 2400 ninja -j8 > ~/migraphx-build-b4.log 2>&1; echo BUILD_B4_RC=$?; tail -1 ~/migraphx-build-b4.log; ninja install > ~/migraphx-install4.log 2>&1; echo INSTALL4_RC=$?; LD_LIBRARY_PATH=~/migraphx-gfx1010-install/lib/migraphx/lib:~/migraphx-deps/install/lib:/opt/rocm/lib ldd -r ~/migraphx-gfx1010-install/lib/migraphx/lib/libmigraphx_gpu.so 2>&1 | grep -c 'undefined symbol'",timeout=2800)
print(o[-1200:])
for name,model,x,ref in [("RELU","relu.onnx","X_relu.npy","ref_relu.npy"),("CHAIN","chain.onnx","X_chain.npy","ref_chain.npy")]:
    rc,o=run(f"cd ~/migraphx-grade && timeout 600 ./harness2 {model} {x} {ref} 2>&1; echo RUN_RC=$?",timeout=700)
    print(f"=== GRADE {name} ===\n", o[-1800:])
print("[done] fusible4")
print("HOLD",flush=True); time.sleep(15)
