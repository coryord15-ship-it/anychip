import subprocess, time, os
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def run(c,timeout=700,env=None):
    e=dict(os.environ); e.update(env or {})
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout,env=e,executable="/bin/bash"); return r.returncode,(r.stdout+r.stderr).strip()
rc,o=run("cd ~/migraphx-grade && timeout 300 ./harness5 relu.onnx X_relu.npy ref_relu.npy 2>&1; echo RUN_RC=$?",timeout=400,env={"HIP_VISIBLE_DEVICES":"1"})
print("=== RELU HVD=1 ===\n", o[-1400:])
rc,o=run("cd ~/migraphx-grade && timeout 300 ./harness5 chain.onnx X_chain.npy ref_chain.npy 2>&1; echo RUN_RC=$?",timeout=400,env={"HIP_VISIBLE_DEVICES":"1","LD_LIBRARY_PATH":"~/rocblas-gfx1010-install/lib:~/migraphx-gfx1010-install/lib/migraphx/lib:~/migraphx-deps/install/lib","ROCBLAS_TENSILE_LIBPATH":"~/rocblas-gfx1010-install/lib/rocblas/library"})
print("=== CHAIN HVD=1 ===\n", o[-1400:])
rc,o=run("cd ~/migraphx-grade && timeout 300 ~/migraphx-gfx1010-install/bin/migraphx-driver run relu.onnx --gpu --fill1 2>&1 | tail -8; echo RC=${PIPESTATUS[0]}",timeout=400,env={"HIP_VISIBLE_DEVICES":"1"})
print("=== DRIVER RUN RELU fill1 ===\n", o[-1200:])
print("[done] grade17")
print("HOLD",flush=True); time.sleep(15)
