import subprocess, os
os.nice(10)
def run(cmd, timeout=1200):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip(), r.returncode
SRC = open("~/rocshmem-grade/xgrade.cc").read()
# host-API variant: replace kernel launches with host put/get calls
SRC = SRC.replace('''__global__ void k_put(int *dst, int *src, size_t bytes, int peer){
    if (threadIdx.x==0 && blockIdx.x==0){ rocshmem_putmem(dst, src, bytes, peer); rocshmem_quiet(); }
}
__global__ void k_get(int *dst, int *src, size_t bytes, int peer){
    if (threadIdx.x==0 && blockIdx.x==0){ rocshmem_getmem(dst, src, bytes, peer); rocshmem_quiet(); }
}''', '''static void k_put(int *dst, int *src, size_t bytes, int peer){ rocshmem_putmem(dst, src, bytes, peer); rocshmem_quiet(); }
static void k_get(int *dst, int *src, size_t bytes, int peer){ rocshmem_getmem(dst, src, bytes, peer); rocshmem_quiet(); }''')
SRC = SRC.replace('k_put<<<1,32>>>(dst, src, BYTES, 0); CK(hipDeviceSynchronize());', 'k_put(dst, src, BYTES, 0); CK(hipDeviceSynchronize());')
SRC = SRC.replace('k_put<<<1,32>>>(dst, src, BYTES, 1); CK(hipDeviceSynchronize());', 'k_put(dst, src, BYTES, 1); CK(hipDeviceSynchronize());')
SRC = SRC.replace('k_get<<<1,32>>>(dst, src, BYTES, 0); CK(hipDeviceSynchronize());', 'k_get(dst, src, BYTES, 0); CK(hipDeviceSynchronize());')
SRC = SRC.replace('k_get<<<1,32>>>(dst, src, BYTES, 1); CK(hipDeviceSynchronize());', 'k_get(dst, src, BYTES, 1); CK(hipDeviceSynchronize());')
SRC = SRC.replace('SOLO_SELF_PUT', 'HOSTAPI_SOLO_SELF_PUT').replace('PUT_0_TO_1','HOST_PUT_0_TO_1').replace('PUT_1_TO_0','HOST_PUT_1_TO_0').replace('GET_1_FROM_0','HOST_GET_1_FROM_0').replace('GET_0_FROM_1','HOST_GET_0_FROM_1')
open("~/rocshmem-grade/xgrade_host.cc","w").write(SRC)
SCRIPT = """#!/bin/bash
cd ~/rocshmem-grade
export OMPI=~/rocshmem-deps/ompi RS=~/rocshmem-gfx1201-1010-install
/opt/rocm/bin/hipcc -c -fgpu-rdc -x hip xgrade_host.cc -I/opt/rocm/include -I$RS/include -I$OMPI/include --offload-arch=gfx1201 --offload-arch=gfx1010 -o xgrade_host.o 2>&1 | tail -5
echo COMPILE_RC=${PIPESTATUS[0]}
/opt/rocm/bin/hipcc -fgpu-rdc --hip-link xgrade_host.o -o xgrade_host $RS/lib/librocshmem.a $OMPI/lib/libmpi.so -L/opt/rocm/lib -lamdhip64 -lhsa-runtime64 2>&1 | tail -5
echo LINK_RC=${PIPESTATUS[0]}
export PATH=~/rocshmem-deps/ompi/bin:~/rocshmem-deps/ucx/bin:$PATH
export LD_LIBRARY_PATH=~/rocshmem-deps/ompi/lib:~/rocshmem-deps/ucx/lib:/opt/rocm/lib:$LD_LIBRARY_PATH
echo "===== HOSTAPI SOLO DEV1 (gfx1010) ====="
GRADE_DEV=1 timeout 240 ./xgrade_host_run.sh 2>/dev/null || GRADE_DEV=1 timeout 240 ~/rocshmem-deps/ompi/bin/mpirun -np 1 --oversubscribe ./xgrade_host; echo H_SOLO1_RC=$?
echo "===== HOSTAPI CROSS -np 2 ====="
timeout 600 ~/rocshmem-deps/ompi/bin/mpirun -np 2 --oversubscribe ./xgrade_host; echo H_CROSS_RC=$?
"""
open("~/rocshmem-grade/build_host.sh","w").write(SCRIPT)
out, rc = run("bash ~/rocshmem-grade/build_host.sh 2>&1", timeout=1500)
print(out[-6000:])
print("[done] rocshmem-14-hostapi")
import time; print("CAPTURE_HOLD", flush=True); time.sleep(20)
