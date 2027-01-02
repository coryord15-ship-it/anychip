import subprocess, os
os.nice(10)
SRC = r'''
#include <mpi.h>
#include <hip/hip_runtime.h>
#include <rocshmem/rocshmem.hpp>
#include <cstdio>
#include <cstring>
#include <cstdlib>
using namespace rocshmem;
#define CK(x) do{ hipError_t e=(x); if(e!=hipSuccess){ printf("HIP_ERR %s @%d\n", hipGetErrorString(e), __LINE__); MPI_Abort(MPI_COMM_WORLD, 2);} }while(0)

__global__ void k_put(int *dst, int *src, size_t bytes, int peer){
    if (threadIdx.x==0 && blockIdx.x==0){ rocshmem_putmem(dst, src, bytes, peer); rocshmem_quiet(); }
}
__global__ void k_get(int *dst, int *src, size_t bytes, int peer){
    if (threadIdx.x==0 && blockIdx.x==0){ rocshmem_getmem(dst, src, bytes, peer); rocshmem_quiet(); }
}
static int verify(int *buf, int base, int n, const char *tag, int rank){
    int bad=0; for(int i=0;i<n;i++) if(buf[i]!=base+i) bad++;
    printf("[rank %d] %s verify base=%d n=%d BAD=%d\n", rank, tag, base, n, bad); fflush(stdout);
    return bad;
}
int main(int argc, char **argv){
    MPI_Init(&argc, &argv);
    int rank, size; MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &size);
    int dev = (size==1 && getenv("GRADE_DEV")) ? atoi(getenv("GRADE_DEV")) : rank;
    CK(hipSetDevice(dev));
    hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, dev));
    printf("[rank %d] DEVICE dev=%d name=%s arch=%s\n", rank, dev, prop.name, prop.gcnArchName); fflush(stdout);
    if (size==2 && rank==0 && !(strstr(prop.name,"9070") && strstr(prop.gcnArchName,"gfx1201"))) { printf("ASSERT_FAIL rank0 not 9070/gfx1201\n"); MPI_Abort(MPI_COMM_WORLD,3); }
    if (size==2 && rank==1 && !(strstr(prop.name,"5700") && strstr(prop.gcnArchName,"gfx1010"))) { printf("ASSERT_FAIL rank1 not 5700/gfx1010\n"); MPI_Abort(MPI_COMM_WORLD,3); }
    if (size==1 && dev==0 && !strstr(prop.gcnArchName,"gfx1201")) { printf("ASSERT_FAIL solo dev0\n"); MPI_Abort(MPI_COMM_WORLD,3); }
    if (size==1 && dev==1 && !strstr(prop.gcnArchName,"gfx1010")) { printf("ASSERT_FAIL solo dev1\n"); MPI_Abort(MPI_COMM_WORLD,3); }
    rocshmem_init();
    int pe = rocshmem_my_pe(); int np = rocshmem_n_pes();
    printf("[rank %d] INIT_OK my_pe=%d n_pes=%d\n", rank, pe, np); fflush(stdout);
    const int N = 4096; const size_t BYTES = N*sizeof(int);
    int *src = (int*)rocshmem_malloc(BYTES);
    int *dst = (int*)rocshmem_malloc(BYTES);
    if(!src || !dst){ printf("[rank %d] MALLOC_FAIL\n", rank); MPI_Abort(MPI_COMM_WORLD,4); }
    int total_bad = 0;
    if (size==1){
        for(int i=0;i<N;i++){ src[i]=7000+i; dst[i]=-1; }
        CK(hipDeviceSynchronize());
        k_put<<<1,32>>>(dst, src, BYTES, 0); CK(hipDeviceSynchronize());
        total_bad += verify(dst, 7000, N, "SOLO_SELF_PUT", rank);
        printf("[rank %d] SOLO %s\n", rank, total_bad==0?"SOLO_PASS":"SOLO_FAIL");
    } else {
        int peer = rank==0?1:0;
        // PUT rank0 -> rank1
        for(int i=0;i<N;i++){ src[i]=1000+i; dst[i]=-7; }
        CK(hipDeviceSynchronize()); rocshmem_barrier_all();
        if(rank==0){ k_put<<<1,32>>>(dst, src, BYTES, 1); CK(hipDeviceSynchronize()); }
        rocshmem_barrier_all();
        if(rank==1) total_bad += verify(dst, 1000, N, "PUT_0_TO_1", rank);
        // PUT rank1 -> rank0
        for(int i=0;i<N;i++){ src[i]=5000+i; dst[i]=-7; }
        CK(hipDeviceSynchronize()); rocshmem_barrier_all();
        if(rank==1){ k_put<<<1,32>>>(dst, src, BYTES, 0); CK(hipDeviceSynchronize()); }
        rocshmem_barrier_all();
        if(rank==0) total_bad += verify(dst, 5000, N, "PUT_1_TO_0", rank);
        // GET rank1 <- rank0
        for(int i=0;i<N;i++){ src[i]=9000+i; dst[i]=-7; }
        CK(hipDeviceSynchronize()); rocshmem_barrier_all();
        if(rank==1){ k_get<<<1,32>>>(dst, src, BYTES, 0); CK(hipDeviceSynchronize()); }
        rocshmem_barrier_all();
        if(rank==1) total_bad += verify(dst, 9000, N, "GET_1_FROM_0", rank);
        // GET rank0 <- rank1
        for(int i=0;i<N;i++){ src[i]=3000+i; dst[i]=-7; }
        CK(hipDeviceSynchronize()); rocshmem_barrier_all();
        if(rank==0){ k_get<<<1,32>>>(dst, src, BYTES, 1); CK(hipDeviceSynchronize()); }
        rocshmem_barrier_all();
        if(rank==0) total_bad += verify(dst, 3000, N, "GET_0_FROM_1", rank);
        int gbad=0; MPI_Reduce(&total_bad, &gbad, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
        if(rank==0) printf("XGRADE bytes_per_transfer=%zu phases=4 TOTAL_BAD=%d %s\n", BYTES, gbad, gbad==0?"XGRADE_PASS":"XGRADE_FAIL");
    }
    rocshmem_free(src); rocshmem_free(dst);
    rocshmem_finalize();
    printf("[rank %d] FINALIZE_OK\n", rank); fflush(stdout);
    MPI_Finalize();
    return total_bad==0?0:1;
}
'''
os.makedirs("~/rocshmem-grade", exist_ok=True)
open("~/rocshmem-grade/xgrade.cc","w").write(SRC)
SCRIPT = """#!/bin/bash
set -x
cd ~/rocshmem-grade
export OMPI=~/rocshmem-deps/ompi RS=~/rocshmem-gfx1201-1010-install
/opt/rocm/bin/hipcc -c -fgpu-rdc -x hip xgrade.cc -I/opt/rocm/include -I$RS/include -I$OMPI/include --offload-arch=gfx1201 --offload-arch=gfx1010 -o xgrade.o
echo COMPILE_RC=$?
/opt/rocm/bin/hipcc -fgpu-rdc --hip-link xgrade.o -o xgrade $RS/lib/librocshmem.a $OMPI/lib/libmpi.so -L/opt/rocm/lib -lamdhip64 -lhsa-runtime64
echo LINK_RC=$?
ls -la xgrade
"""
open("~/rocshmem-grade/build.sh","w").write(SCRIPT)
r = subprocess.run("bash ~/rocshmem-grade/build.sh 2>&1 | tail -30", shell=True, capture_output=True, text=True, timeout=1200)
print(r.stdout[-5000:]); print(r.stderr[-1000:])
print("[done] rocshmem-11-gradebuild")
import time; print("CAPTURE_HOLD", flush=True); time.sleep(20)
