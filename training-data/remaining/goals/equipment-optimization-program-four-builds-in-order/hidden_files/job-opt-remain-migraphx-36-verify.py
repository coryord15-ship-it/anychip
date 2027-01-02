import subprocess, time, os
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def run(c,timeout=700,env=None):
    e=dict(os.environ); e.update(env or {})
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout,env=e,executable="/bin/bash"); return r.returncode,(r.stdout+r.stderr).strip()
rc,o=run("~/migraphx-gfx1010-install/bin/migraphx-driver --help 2>&1 | head -30",timeout=120)
print("DRIVER_HELP", o[-1500:])
for label,cmd,env in [
  ("OURS_VERIFY_RELU_1010","cd ~/migraphx-grade && timeout 300 ~/migraphx-gfx1010-install/bin/migraphx-driver verify relu.onnx --gpu 2>&1 | tail -6; echo RC=${PIPESTATUS[0]}",{"HIP_VISIBLE_DEVICES":"1"}),
  ("OURS_VERIFY_CHAIN_1010","cd ~/migraphx-grade && timeout 300 ~/migraphx-gfx1010-install/bin/migraphx-driver verify chain.onnx --gpu 2>&1 | tail -6; echo RC=${PIPESTATUS[0]}",{"HIP_VISIBLE_DEVICES":"1","LD_LIBRARY_PATH":"~/rocblas-gfx1010-install/lib","ROCBLAS_TENSILE_LIBPATH":"~/rocblas-gfx1010-install/lib/rocblas/library"}),
  ("STOCK_VERIFY_RELU_1201","cd ~/migraphx-grade && timeout 300 /opt/rocm/bin/migraphx-driver verify relu.onnx --gpu 2>&1 | tail -6; echo RC=${PIPESTATUS[0]}",{"HIP_VISIBLE_DEVICES":"0","TENSILE_AUTO_GSU_ALGO":"1"}),
]:
    rc,o=run(cmd,timeout=400,env=env); print(f"=== {label} ===\n", o[-1200:])
print("[done] verify")
print("HOLD",flush=True); time.sleep(15)
