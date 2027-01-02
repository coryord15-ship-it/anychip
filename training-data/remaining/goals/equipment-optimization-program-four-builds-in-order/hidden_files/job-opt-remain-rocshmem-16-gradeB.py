import subprocess, os
os.nice(10)
def run(cmd, timeout=1500):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip(), r.returncode
out, rc = run("for f in 0000:07:00.0 0000:07:00.1; do echo on | sudo tee /sys/bus/pci/devices/$f/power/control >/dev/null; cat /sys/bus/pci/devices/$f/power/control; done")
print("=== power ==="); print(out)
SCRIPT = """#!/bin/bash
cd ~/rocshmem-grade
export OMPI=~/rocshmem-deps/ompi RS=~/rocshmem-ro-install
for v in xgrade xgrade_host; do
/opt/rocm/bin/hipcc -c -fgpu-rdc -x hip $v.cc -I/opt/rocm/include -I$RS/include -I$OMPI/include --offload-arch=gfx1201 --offload-arch=gfx1010 -o ${v}_ro.o 2>&1 | tail -3
/opt/rocm/bin/hipcc -fgpu-rdc --hip-link ${v}_ro.o -o ${v}_ro $RS/lib/librocshmem.a $OMPI/lib/libmpi.so -L/opt/rocm/lib -lamdhip64 -lhsa-runtime64 2>&1 | tail -3
echo BUILT_${v}_RC=$?
done
export PATH=~/rocshmem-deps/ompi/bin:~/rocshmem-deps/ucx/bin:$PATH
export LD_LIBRARY_PATH=~/rocshmem-deps/ompi/lib:~/rocshmem-deps/ucx/lib:/opt/rocm/lib:$LD_LIBRARY_PATH
echo "===== RO DEVICE-API SOLO DEV1 ====="
GRADE_DEV=1 timeout 240 ~/rocshmem-deps/ompi/bin/mpirun -np 1 --oversubscribe ./xgrade_ro; echo RO_SOLO1_RC=$?
echo "===== RO DEVICE-API CROSS ====="
timeout 600 ~/rocshmem-deps/ompi/bin/mpirun -np 2 --oversubscribe ./xgrade_ro; echo RO_CROSS_RC=$?
echo "===== RO HOST-API CROSS ====="
timeout 600 ~/rocshmem-deps/ompi/bin/mpirun -np 2 --oversubscribe ./xgrade_host_ro; echo RO_HCROSS_RC=$?
"""
open("~/rocshmem-grade/runB.sh","w").write(SCRIPT)
out, rc = run("bash ~/rocshmem-grade/runB.sh 2>&1", timeout=2400)
print(out[-7500:])
print("[done] rocshmem-16-gradeB")
import time; print("CAPTURE_HOLD", flush=True); time.sleep(20)
