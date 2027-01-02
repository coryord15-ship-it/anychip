import subprocess, time, os
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def run(c,timeout=900,env=None):
    e=dict(os.environ); e.update(env or {})
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout,env=e); return r.returncode,(r.stdout+r.stderr).strip()
rc,o=run("/opt/rocm/llvm/bin/clang++ -O2 -std=c++17 -D__HIP_PLATFORM_AMD__ -I~/migraphx-gfx1010-install/include -I~/migraphx-deps/install/include -I/opt/rocm/include -o ~/migraphx-grade/harness2 ~/migraphx-grade/harness2.cpp -L~/migraphx-gfx1010-install/lib -L~/migraphx-gfx1010-install/lib/migraphx/lib -Wl,-rpath,~/migraphx-gfx1010-install/lib/migraphx/lib:~/migraphx-gfx1010-install/lib:~/migraphx-deps/install/lib -lmigraphx_c -lamdhip64 2>&1 | head -10; ls -la ~/migraphx-grade/harness2",timeout=900)
print("HARNESS2_BUILD", o[-1000:])
for name,model,x,ref in [("RELU","relu.onnx","X_relu.npy","ref_relu.npy"),("CHAIN","chain.onnx","X_chain.npy","ref_chain.npy")]:
    rc,o=run(f"cd ~/migraphx-grade && timeout 600 ./harness2 {model} {x} {ref} 2>&1; echo RUN_RC=$?",timeout=700)
    print(f"=== GRADE {name} ===\n", o[-1800:])
# stock python-path segfault sanity: stock python migraphx on gfx1010 (device ordinal 1) still crashes?
rc,o=run("cat ~/sweep/rem/mgx.py 2>/dev/null | head -3; ls ~/sweep/rem/ 2>/dev/null | head",timeout=120)
print("SWEEP_LEFTOVER", o[-400:])
print("[done] grade4")
print("HOLD",flush=True); time.sleep(15)
