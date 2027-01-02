import subprocess, time, os
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def run(c,timeout=900,env=None):
    e=dict(os.environ); e.update(env or {})
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout,env=e,executable="/bin/bash"); return r.returncode,(r.stdout+r.stderr).strip()
rc,o=run("cd ~/migraphx-grade && /opt/rocm/llvm/bin/clang++ -O2 -std=c++17 -D__HIP_PLATFORM_AMD__ -I~/migraphx-gfx1010-install/include -I~/migraphx-deps/install/include -I/opt/rocm/include -o harness2 harness2.cpp -L~/migraphx-gfx1010-install/lib -L~/migraphx-gfx1010-install/lib/migraphx/lib -L/opt/rocm/lib -Wl,-rpath,~/migraphx-gfx1010-install/lib/migraphx/lib:~/migraphx-gfx1010-install/lib:~/migraphx-deps/install/lib -lmigraphx_c -lamdhip64 > harness2-build.log 2>&1; echo BUILD_RC=$?; grep -E 'error|undefined' harness2-build.log | head -8; ls -la harness2 2>&1 | head -1",timeout=900)
print("BUILD", o[-1200:])
for name,model,x,ref in [("RELU","relu.onnx","X_relu.npy","ref_relu.npy"),("CHAIN","chain.onnx","X_chain.npy","ref_chain.npy")]:
    rc,o=run(f"cd ~/migraphx-grade && timeout 600 ./harness2 {model} {x} {ref} 2>&1; echo RUN_RC=$?",timeout=700)
    print(f"=== GRADE {name} ===\n", o[-1800:])
rc,o=run("head -30 ~/sweep/rem/mgx3.py 2>/dev/null; echo ===RUN===; cd ~/sweep/rem && HIP_VISIBLE_DEVICES=1 timeout 300 python3 mgx3.py 2>&1 | tail -5; echo STOCK_PY_RC=${PIPESTATUS[0]}",timeout=400)
print("STOCK_PY_GFX1010", o[-1500:])
print("[done] grade9")
print("HOLD",flush=True); time.sleep(15)
