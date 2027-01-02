import subprocess, time, os
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def run(c,timeout=900,env=None):
    e=dict(os.environ); e.update(env or {})
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout,env=e); return r.returncode,(r.stdout+r.stderr).strip()
rc,o=run("/opt/rocm/llvm/bin/clang++ -O2 -std=c++17 -I~/migraphx-gfx1010-install/include -I~/migraphx-deps/install/include -I/opt/rocm/include -o ~/migraphx-grade/harness ~/migraphx-grade/harness.cpp -L~/migraphx-gfx1010-install/lib -Wl,-rpath,~/migraphx-gfx1010-install/lib:~/migraphx-deps/install/lib -lmigraphx_onnx -lmigraphx_gpu -lmigraphx -lamdhip64 2>&1 | head -15; ls -la ~/migraphx-grade/harness",timeout=900)
print("HARNESS_BUILD", o[-1200:])
for name,model,x,ref in [("RELU","relu.onnx","X_relu.npy","ref_relu.npy"),("CHAIN","chain.onnx","X_chain.npy","ref_chain.npy")]:
    rc,o=run(f"cd ~/migraphx-grade && timeout 600 ./harness {model} {x} {ref} 2>&1; echo RUN_RC=$?",timeout=700)
    print(f"=== GRADE {name} ===\n", o[-1800:])
rc,o=run("cd ~/migraphx-grade && timeout 300 gdb -batch -ex run -ex bt -ex 'info registers rip' --args ~/migraphx-gfx1010-install/bin/migraphx-driver read relu.onnx 2>&1 | tail -30; echo GDB_DONE",timeout=400)
print("DRIVER_GDB", o[-2500:])
print("[done] grade2")
print("HOLD",flush=True); time.sleep(15)
