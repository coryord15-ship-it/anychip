import subprocess, time, os
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def run(c,timeout=700,env=None):
    e=dict(os.environ); e.update(env or {})
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout,env=e,executable="/bin/bash"); return r.returncode,(r.stdout+r.stderr).strip()
rc,o=run("cd ~/migraphx-grade && timeout 300 gdb -batch -ex run -ex bt --args ./harness5 relu.onnx X_relu.npy ref_relu.npy 2>&1 | tail -25",timeout=400,env={"HIP_VISIBLE_DEVICES":"1"})
print("GDB_HVD1", o[-2600:])
print("[done] gdb")
print("HOLD",flush=True); time.sleep(15)
