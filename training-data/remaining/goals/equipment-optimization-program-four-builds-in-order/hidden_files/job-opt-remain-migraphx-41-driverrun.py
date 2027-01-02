import subprocess, time, os
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def run(c,timeout=700,env=None):
    e=dict(os.environ); e.update(env or {})
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout,env=e,executable="/bin/bash"); return r.returncode,(r.stdout+r.stderr).strip()
rc,o=run("~/migraphx-gfx1010-install/bin/migraphx-driver run --help 2>&1 | head -40",timeout=120)
print("RUN_HELP", o[-2000:])
rc,o=run("~/migraphx-grade-venv/bin/python -c \"import numpy as np; np.load('~/migraphx-grade/X_relu.npy').astype(np.float32).tofile('~/migraphx-grade/X_relu.bin'); np.load('~/migraphx-grade/X_chain.npy').astype(np.float32).tofile('~/migraphx-grade/X_chain.bin'); print('BINS OK')\"",timeout=120)
print(o[-200:])
rc,o=run("cd ~/migraphx-grade && timeout 300 ~/migraphx-gfx1010-install/bin/migraphx-driver run relu.onnx --gpu --input 'X@X_relu.bin' 2>&1 | head -20; echo RC=${PIPESTATUS[0]}",timeout=400,env={"HIP_VISIBLE_DEVICES":"1"})
print("=== DRIVER RUN RELU with input ===\n", o[-1800:])
print("[done] driverrun")
print("HOLD",flush=True); time.sleep(15)
