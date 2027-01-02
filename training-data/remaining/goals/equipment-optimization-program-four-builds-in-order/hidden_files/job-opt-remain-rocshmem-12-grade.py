import subprocess, os
os.nice(10)
def run(cmd, timeout=900):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip(), r.returncode
out, rc = run("for f in 0000:07:00.0 0000:07:00.1; do echo on | sudo tee /sys/bus/pci/devices/$f/power/control; cat /sys/bus/pci/devices/$f/power/control; done")
print("=== 5700 power/control ==="); print(out)
SCRIPT = """#!/bin/bash
export PATH=~/rocshmem-deps/ompi/bin:~/rocshmem-deps/ucx/bin:$PATH
export LD_LIBRARY_PATH=~/rocshmem-deps/ompi/lib:~/rocshmem-deps/ucx/lib:/opt/rocm/lib:$LD_LIBRARY_PATH
cd ~/rocshmem-grade
echo "===== SOLO DEV0 (gfx1201) ====="
GRADE_DEV=0 timeout 240 ~/rocshmem-deps/ompi/bin/mpirun -np 1 --oversubscribe ./xgrade; echo SOLO0_RC=$?
echo "===== SOLO DEV1 (gfx1010) ====="
GRADE_DEV=1 timeout 240 ~/rocshmem-deps/ompi/bin/mpirun -np 1 --oversubscribe ./xgrade; echo SOLO1_RC=$?
echo "===== CROSS -np 2 (rank0=dev0 9070, rank1=dev1 5700) ====="
timeout 600 ~/rocshmem-deps/ompi/bin/mpirun -np 2 --oversubscribe ./xgrade; echo CROSS_RC=$?
"""
open("~/rocshmem-grade/run.sh","w").write(SCRIPT)
out, rc = run("bash ~/rocshmem-grade/run.sh 2>&1", timeout=1500)
print(out[-7000:])
print("[done] rocshmem-12-grade")
import time; print("CAPTURE_HOLD", flush=True); time.sleep(20)
