import subprocess, time, os
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def run(c,timeout=3300):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout); return r.returncode,(r.stdout+r.stderr).strip()
S="~/src/AMDMIGraphX"
rc,o=run(f"sed -n '1386,1424p' {S}/src/targets/gpu/mlir.cpp")
print("ELSE_BLOCK", o[-2200:])
PATCH=r'''
f="~/src/AMDMIGraphX/src/targets/gpu/mlir.cpp"
s=open(f).read()
anchor="#else\n"
i=s.find(anchor, s.find("#ifdef MIGRAPHX_MLIR", s.find("bool is_module_fusible")-2000) if False else 0)
# find the #else that follows line 1386 region: use the stub block start marker by locating '#else' after the is_module_fusible definition
idx=s.find("bool is_module_fusible")
else_idx=s.find("\n#else", idx)
assert else_idx>0, "else not found"
stub="\nbool is_module_fusible(const module&, const context&, const value&) { return false; }\n"
if "bool is_module_fusible(const module&, const context&, const value&)" not in s:
    s=s[:else_idx+len("\n#else")]+stub+s[else_idx+len("\n#else"):]
    open(f,"w").write(s); print("STUB_ADDED at", else_idx)
else:
    print("STUB_ALREADY_PRESENT")
'''
open("/tmp/patch2.py","w").write(PATCH); rc,o=run("python3 /tmp/patch2.py"); print(o[-600:])
rc,o=run("cd ~/migraphx-build2 && timeout 2400 ninja -j8 > ~/migraphx-build-b3.log 2>&1; echo BUILD_B3_RC=$?; grep 'error:' ~/migraphx-build-b3.log | sort -u | head -5; tail -2 ~/migraphx-build-b3.log; ninja install > ~/migraphx-install3.log 2>&1; echo INSTALL3_RC=$?",timeout=2800)
print(o[-1500:])
for name,model,x,ref in [("RELU","relu.onnx","X_relu.npy","ref_relu.npy"),("CHAIN","chain.onnx","X_chain.npy","ref_chain.npy")]:
    rc,o=run(f"cd ~/migraphx-grade && timeout 600 ./harness2 {model} {x} {ref} 2>&1; echo RUN_RC=$?",timeout=700)
    print(f"=== GRADE {name} ===\n", o[-1800:])
print("[done] fusible3")
print("HOLD",flush=True); time.sleep(15)
