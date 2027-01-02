import subprocess, os
os.nice(10)
def run(cmd, timeout=900):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip(), r.returncode
CPP = r'''
#include <mpi.h>
#include <hip/hip_runtime.h>
#include <rocshmem/rocshmem.hpp>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <chrono>
using namespace rocshmem;
#define CK(x) do{ hipError_t e=(x); if(e!=hipSuccess){ printf("HIP_ERR %s @%d\n", hipGetErrorString(e), __LINE__); fflush(stdout); MPI_Abort(MPI_COMM_WORLD, 2);} }while(0)
// cooperative device API: ALL threads in the block call putmem/getmem (library partitions the work)
__global__ void k_put_coop(int *dst, int *src, size_t bytes, int peer){
    rocshmem_putmem(dst, src, bytes, peer);
    if (threadIdx.x==0 && blockIdx.x==0) rocshmem_quiet();
}
__global__ void k_get_coop(int *dst, int *src, size_t bytes, int peer){
    rocshmem_getmem(dst, src, bytes, peer);
    if (threadIdx.x==0 && blockIdx.x==0) rocshmem_quiet();
}
__global__ void k_fill(int *buf, int base, int n){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) buf[i]=base+i; }
__global__ void k_poison(int *buf, int n){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) buf[i]=-559030611; }
static double now_us(){ return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double median(std::vector<double> v){ std::sort(v.begin(), v.end()); return v[v.size()/2]; }
int rank; int *ssrc, *sdst; const size_t MAXB = 16ull*1024*1024;
static void dev_fill(int base, size_t bytes){ int n=bytes/4; k_fill<<<(n+255)/256,256>>>(ssrc, base, n); CK(hipDeviceSynchronize()); }
static void dev_poison(size_t bytes){ int n=bytes/4; k_poison<<<(n+255)/256,256>>>(sdst, n); CK(hipDeviceSynchronize()); }
static int verify_local_dst(int base, size_t bytes){ int n=bytes/4, bad=0; for(int i=0;i<n;i++) if(sdst[i]!=base+i) bad++; return bad; }
int main(int argc, char **argv){
    MPI_Init(&argc, &argv); int size; MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &size);
    CK(hipSetDevice(rank));
    hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, rank));
    printf("[rank %d] DEVICE name=%s arch=%s\n", rank, prop.name, prop.gcnArchName); fflush(stdout);
    if (rank==0 && !strstr(prop.gcnArchName,"gfx1201")) { printf("ASSERT_FAIL0\n"); MPI_Abort(MPI_COMM_WORLD,3); }
    if (rank==1 && !strstr(prop.gcnArchName,"gfx1010")) { printf("ASSERT_FAIL1\n"); MPI_Abort(MPI_COMM_WORLD,3); }
    rocshmem_init(); printf("[rank %d] INIT_OK\n", rank); fflush(stdout);
    ssrc=(int*)rocshmem_malloc(MAXB); sdst=(int*)rocshmem_malloc(MAXB);
    if(!ssrc||!sdst){ printf("MALLOC_FAIL\n"); MPI_Abort(MPI_COMM_WORLD,4); }
    const size_t SIZES[] = {1024,16384,262144,1048576,16777216};
    // modes: 0=COOP_PUT01 1=COOP_GET01 2=HOSTGET_DEVFILL
    const char* MN[3]={"COOP_DEV_PUT_0TO1","COOP_DEV_GET_0FROM1","HOST_GET_0FROM1_DEVFILLED_SRC"};
    for(size_t si=0; si<5; si++){
        size_t bytes=SIZES[si]; int k, rounds;
        if(bytes<=16384){ k=100; rounds=11; } else if(bytes<=1048576){ k=10; rounds=11; } else { k=2; rounds=7; }
        bool valid[3]; std::vector<double> samples[3];
        for(int m=0;m<3;m++){
            int base = 200000 + (int)si*1000 + m*13;
            // source side device-filled: put -> rank0 src; get modes -> rank1 src. dest device-poisoned on receiver.
            if(m==0){ if(rank==0) dev_fill(base,bytes); if(rank==1) dev_poison(bytes); }
            else { if(rank==1) dev_fill(base,bytes); if(rank==0) dev_poison(bytes); }
            rocshmem_barrier_all();
            if(rank==0){
                if(m==0){ k_put_coop<<<1,256>>>(sdst, ssrc, bytes, 1); CK(hipDeviceSynchronize()); }
                if(m==1){ k_get_coop<<<1,256>>>(sdst, ssrc, bytes, 1); CK(hipDeviceSynchronize()); }
                if(m==2){ rocshmem_getmem(sdst, ssrc, bytes, 1); rocshmem_quiet(); CK(hipDeviceSynchronize()); }
            }
            rocshmem_barrier_all();
            int bad=-1;
            if(m==0 && rank==1) bad=verify_local_dst(base,bytes);
            if(m!=0 && rank==0) bad=verify_local_dst(base,bytes);
            int root = (m==0)?1:0; MPI_Bcast(&bad,1,MPI_INT,root,MPI_COMM_WORLD);
            valid[m]=(bad==0);
            if(rank==0) printf("VERIFY2 size=%zu path=%s BAD=%d %s\n", bytes, MN[m], bad, valid[m]?"VALID":"INVALID"); fflush(stdout);
            rocshmem_barrier_all();
        }
        for(int r=0;r<rounds;r++) for(int m=0;m<3;m++){
            if(!valid[m]) continue;
            rocshmem_barrier_all();
            if(rank==0){
                auto one=[&](){
                    if(m==0){ k_put_coop<<<1,256>>>(sdst, ssrc, bytes, 1); CK(hipDeviceSynchronize()); }
                    if(m==1){ k_get_coop<<<1,256>>>(sdst, ssrc, bytes, 1); CK(hipDeviceSynchronize()); }
                    if(m==2){ rocshmem_getmem(sdst, ssrc, bytes, 1); rocshmem_quiet(); CK(hipDeviceSynchronize()); }
                };
                one(); double t0=now_us(); for(int i=0;i<k;i++) one(); samples[m].push_back((now_us()-t0)/k);
            }
            rocshmem_barrier_all();
        }
        if(rank==0) for(int m=0;m<3;m++){
            if(valid[m]){ double md=median(samples[m]); printf("RESULT2 size=%zu path=%s median_us=%.3f bw_gbs=%.3f samples=%zu\n", bytes, MN[m], md, (bytes/(md*1e-6))/1e9, samples[m].size()); }
            else printf("RESULT2 size=%zu path=%s INVALID\n", bytes, MN[m]);
            fflush(stdout);
        }
        rocshmem_barrier_all();
    }
    rocshmem_free(ssrc); rocshmem_free(sdst); rocshmem_finalize();
    printf("[rank %d] FINALIZE_OK\n", rank); fflush(stdout);
    MPI_Finalize(); return 0;
}
'''
os.makedirs("~/rocshmem-lat", exist_ok=True)
open("~/rocshmem-lat/latbench2.cc","w").write(CPP)
SCRIPT = """#!/bin/bash
for f in 0000:07:00.0 0000:07:00.1; do echo on | sudo tee /sys/bus/pci/devices/$f/power/control >/dev/null; done
cd ~/rocshmem-lat
export OMPI=~/rocshmem-deps/ompi RS=~/rocshmem-gfx1201-1010-install
/opt/rocm/bin/hipcc -c -fgpu-rdc -x hip latbench2.cc -I/opt/rocm/include -I$RS/include -I$OMPI/include --offload-arch=gfx1201 --offload-arch=gfx1010 -o latbench2.o 2>&1 | tail -3
echo COMPILE_RC=${PIPESTATUS[0]}
/opt/rocm/bin/hipcc -fgpu-rdc --hip-link latbench2.o -o latbench2 $RS/lib/librocshmem.a $OMPI/lib/libmpi.so -L/opt/rocm/lib -lamdhip64 -lhsa-runtime64 2>&1 | tail -3
echo LINK_RC=${PIPESTATUS[0]}
export PATH=~/rocshmem-deps/ompi/bin:~/rocshmem-deps/ucx/bin:$PATH
export LD_LIBRARY_PATH=~/rocshmem-deps/ompi/lib:~/rocshmem-deps/ucx/lib:/opt/rocm/lib:$LD_LIBRARY_PATH
timeout 2400 ~/rocshmem-deps/ompi/bin/mpirun -np 2 --oversubscribe ./latbench2 2>&1 | tee bench2.log
echo BENCH2_RC=${PIPESTATUS[0]}
"""
open("~/rocshmem-lat/run_bench2.sh","w").write(SCRIPT)
out, rc = run("bash ~/rocshmem-lat/run_bench2.sh 2>&1", timeout=3000)
print(out[-7000:])
print("[done] shmemlat-06-bench2")
import time; print("CAPTURE_HOLD", flush=True); time.sleep(20)
