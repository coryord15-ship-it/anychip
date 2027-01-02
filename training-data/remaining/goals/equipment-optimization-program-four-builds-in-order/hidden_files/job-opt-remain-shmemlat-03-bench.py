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
__global__ void k_put(int *dst, int *src, size_t bytes, int peer){
    if (threadIdx.x==0 && blockIdx.x==0){ rocshmem_putmem(dst, src, bytes, peer); rocshmem_quiet(); }
}
__global__ void k_get(int *dst, int *src, size_t bytes, int peer){
    if (threadIdx.x==0 && blockIdx.x==0){ rocshmem_getmem(dst, src, bytes, peer); rocshmem_quiet(); }
}
static double now_us(){ return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double median(std::vector<double> v){ std::sort(v.begin(), v.end()); return v[v.size()/2]; }

enum Path { P_DEV_PUT01, P_HOST_PUT01, P_DEV_GET01, P_HOST_GET01, P_HOST_PUT10, P_MC01, P_MC10, P_STG01, P_STG10, NPATH };
const char* PNAMES[NPATH] = {"SHMEM_DEV_PUT_0TO1","SHMEM_HOST_PUT_0TO1","SHMEM_DEV_GET_0FROM1","SHMEM_HOST_GET_0FROM1","SHMEM_HOST_PUT_1TO0","MEMCPY_P2P_0TO1","MEMCPY_P2P_1TO0","HOST_STAGED_0TO1","HOST_STAGED_1TO0"};
// executor rank for each path (-1 = rank0-only non-shmem, still rank0)
static int executor(Path p){ return p==P_HOST_PUT10 ? 1 : 0; }

int rank;
int *ssrc, *sdst;              // symmetric (per-rank heap ptrs, same VA on both PEs)
char *plain0, *plain1;         // rank0-only plain buffers on dev0 / dev1
char *pinned;                  // rank0 pinned host buffer
const size_t MAXB = 16ull*1024*1024;

static void fill_sym_src(int base, size_t bytes){
    int n = bytes/4;
    for(int i=0;i<n;i++) ssrc[i]=base+i;
    CK(hipDeviceSynchronize());
}
static int verify_local_dst(int base, size_t bytes){
    int n = bytes/4, bad=0;
    for(int i=0;i<n;i++) if(sdst[i]!=base+i) bad++;
    return bad;
}
static void poison_sym_dst(size_t bytes){ memset(sdst, 0xA5, bytes); CK(hipDeviceSynchronize()); }

// one transfer of `bytes` on path p (executor only; barriers handled by caller)
static void xfer(Path p, size_t bytes){
    switch(p){
      case P_DEV_PUT01: k_put<<<1,32>>>(sdst, ssrc, bytes, 1); CK(hipDeviceSynchronize()); break;
      case P_HOST_PUT01: rocshmem_putmem(sdst, ssrc, bytes, 1); rocshmem_quiet(); CK(hipDeviceSynchronize()); break;
      case P_DEV_GET01: k_get<<<1,32>>>(sdst, ssrc, bytes, 1); CK(hipDeviceSynchronize()); break;
      case P_HOST_GET01: rocshmem_getmem(sdst, ssrc, bytes, 1); rocshmem_quiet(); CK(hipDeviceSynchronize()); break;
      case P_HOST_PUT10: rocshmem_putmem(sdst, ssrc, bytes, 0); rocshmem_quiet(); CK(hipDeviceSynchronize()); break;
      case P_MC01: CK(hipMemcpy(plain1, plain0, bytes, hipMemcpyDeviceToDevice)); break;
      case P_MC10: CK(hipMemcpy(plain0, plain1, bytes, hipMemcpyDeviceToDevice)); break;
      case P_STG01: CK(hipMemcpy(pinned, plain0, bytes, hipMemcpyDeviceToHost)); CK(hipMemcpy(plain1, pinned, bytes, hipMemcpyHostToDevice)); break;
      case P_STG10: CK(hipMemcpy(pinned, plain1, bytes, hipMemcpyDeviceToHost)); CK(hipMemcpy(plain0, pinned, bytes, hipMemcpyHostToDevice)); break;
      default: break;
    }
}

int main(int argc, char **argv){
    MPI_Init(&argc, &argv);
    int size; MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &size);
    if(size!=2){ printf("NEED NP2\n"); return 9; }
    int dev = rank;
    CK(hipSetDevice(dev));
    hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, dev));
    printf("[rank %d] DEVICE dev=%d name=%s arch=%s\n", rank, dev, prop.name, prop.gcnArchName); fflush(stdout);
    if (rank==0 && !(strstr(prop.name,"9070") && strstr(prop.gcnArchName,"gfx1201"))) { printf("ASSERT_FAIL rank0\n"); MPI_Abort(MPI_COMM_WORLD,3); }
    if (rank==1 && !(strstr(prop.name,"5700") && strstr(prop.gcnArchName,"gfx1010"))) { printf("ASSERT_FAIL rank1\n"); MPI_Abort(MPI_COMM_WORLD,3); }
    rocshmem_init();
    printf("[rank %d] INIT_OK pe=%d npes=%d\n", rank, rocshmem_my_pe(), rocshmem_n_pes()); fflush(stdout);
    ssrc = (int*)rocshmem_malloc(MAXB);
    sdst = (int*)rocshmem_malloc(MAXB);
    if(!ssrc || !sdst){ printf("SHMEM_MALLOC_FAIL rank %d\n", rank); MPI_Abort(MPI_COMM_WORLD,4); }
    if(rank==0){
        // plain peer buffers + pinned staging (rank0 process drives both devices)
        CK(hipSetDevice(0)); CK(hipMalloc(&plain0, MAXB));
        CK(hipSetDevice(1)); CK(hipMalloc(&plain1, MAXB));
        CK(hipSetDevice(0));
        hipError_t e1 = hipDeviceEnablePeerAccess(1, 0); printf("PEER_ENABLE 0->1 rc=%d %s\n", (int)e1, hipGetErrorString(e1));
        CK(hipSetDevice(1)); hipError_t e2 = hipDeviceEnablePeerAccess(0, 0); printf("PEER_ENABLE 1->0 rc=%d %s\n", (int)e2, hipGetErrorString(e2));
        CK(hipSetDevice(0));
        CK(hipHostMalloc(&pinned, MAXB, hipHostMallocDefault));
        printf("PLAIN_AND_PINNED_OK\n"); fflush(stdout);
    }
    rocshmem_barrier_all();

    const size_t SIZES[] = {64,256,1024,4096,16384,65536,262144,1048576,4194304,16777216};
    std::vector<int> hostpat(MAXB/4);
    for(size_t si=0; si<sizeof(SIZES)/sizeof(SIZES[0]); si++){
        size_t bytes = SIZES[si];
        int k, rounds;
        if(bytes<=4096){ k=200; rounds=15; } else if(bytes<=65536){ k=50; rounds=15; }
        else if(bytes<=1048576){ k=10; rounds=11; } else if(bytes<=4194304){ k=3; rounds=9; }
        else { k=2; rounds=7; }
        // ---- correctness per path at this size ----
        bool valid[NPATH];
        for(int pi=0; pi<NPATH; pi++){
            Path p = (Path)pi; int ex = executor(p); valid[pi]=false;
            int base = 100000 + (int)si*1000 + pi*7;
            // prepare source data on the source side
            if(p==P_DEV_PUT01||p==P_HOST_PUT01){ if(rank==0) fill_sym_src(base, bytes); if(rank==1) poison_sym_dst(bytes); }
            if(p==P_DEV_GET01||p==P_HOST_GET01){ if(rank==1) fill_sym_src(base, bytes); if(rank==0) poison_sym_dst(bytes); }
            if(p==P_HOST_PUT10){ if(rank==1) fill_sym_src(base, bytes); if(rank==0) poison_sym_dst(bytes); }
            if(p==P_MC01||p==P_MC10||p==P_STG01||p==P_STG10){
                if(rank==0){ for(size_t i=0;i<bytes/4;i++) hostpat[i]=base+(int)i;
                    char* srcp = (p==P_MC01||p==P_STG01)? plain0 : plain1;
                    char* dstp = (p==P_MC01||p==P_STG01)? plain1 : plain0;
                    CK(hipMemcpy(srcp, hostpat.data(), bytes, hipMemcpyHostToDevice));
                    CK(hipMemset(dstp, 0xA5, bytes)); CK(hipDeviceSynchronize()); }
            }
            rocshmem_barrier_all();
            if(rank==ex) xfer(p, bytes);
            rocshmem_barrier_all();
            int bad = -1;
            if(p==P_DEV_PUT01||p==P_HOST_PUT01){ if(rank==1) bad = verify_local_dst(base, bytes); }
            if(p==P_DEV_GET01||p==P_HOST_GET01){ if(rank==0) bad = verify_local_dst(base, bytes); }
            if(p==P_HOST_PUT10){ if(rank==0) bad = verify_local_dst(base, bytes); }
            if(p==P_MC01||p==P_MC10||p==P_STG01||p==P_STG10){
                if(rank==0){ char* dstp = (p==P_MC01||p==P_STG01)? plain1 : plain0;
                    CK(hipMemcpy(hostpat.data(), dstp, bytes, hipMemcpyDeviceToHost));
                    bad=0; for(size_t i=0;i<bytes/4;i++) if(hostpat[i]!=base+(int)i) bad++; }
            }
            int gbad = bad; MPI_Bcast(&gbad, 1, MPI_INT, (p==P_DEV_PUT01||p==P_HOST_PUT01)?1:0, MPI_COMM_WORLD);
            valid[pi] = (gbad==0);
            if(rank==0) printf("VERIFY size=%zu path=%s BAD=%d %s\n", bytes, PNAMES[pi], gbad, valid[pi]?"VALID":"INVALID"); fflush(stdout);
            rocshmem_barrier_all();
        }
        // ---- interleaved timing: rounds x paths, batch of k, median of per-op samples ----
        std::vector<double> samples[NPATH];
        for(int r=0;r<rounds;r++){
            for(int pi=0; pi<NPATH; pi++){
                if(!valid[pi]) continue;
                Path p=(Path)pi; int ex=executor(p);
                rocshmem_barrier_all();
                double dt=0;
                if(rank==ex){
                    xfer(p, bytes); // warm within round
                    double t0=now_us();
                    for(int i=0;i<k;i++) xfer(p, bytes);
                    CK(hipDeviceSynchronize());
                    dt = (now_us()-t0)/k;
                }
                rocshmem_barrier_all();
                if(rank==ex) samples[pi].push_back(dt);
            }
        }
        for(int pi=0; pi<NPATH; pi++){
            int ex=executor((Path)pi);
            if(rank==ex){
                if(valid[pi]){ double m = median(samples[pi]); double bw = (m>0)? (bytes/(m*1e-6))/1e9 : 0;
                    printf("RESULT size=%zu path=%s median_us=%.3f bw_gbs=%.3f samples=%zu\n", bytes, PNAMES[pi], m, bw, samples[pi].size()); }
                else printf("RESULT size=%zu path=%s INVALID\n", bytes, PNAMES[pi]);
                fflush(stdout);
            }
        }
        rocshmem_barrier_all();
    }
    rocshmem_barrier_all();
    rocshmem_free(ssrc); rocshmem_free(sdst);
    rocshmem_finalize();
    printf("[rank %d] FINALIZE_OK\n", rank); fflush(stdout);
    MPI_Finalize();
    return 0;
}
'''
os.makedirs("~/rocshmem-lat", exist_ok=True)
open("~/rocshmem-lat/latbench.cc","w").write(CPP)
SCRIPT = """#!/bin/bash
set -x
for f in 0000:07:00.0 0000:07:00.1; do echo on | sudo tee /sys/bus/pci/devices/$f/power/control; cat /sys/bus/pci/devices/$f/power/control; done
echo "===== CLOCKS BEFORE ====="
/opt/rocm/bin/rocm-smi --showproductname --showclock --showtemp --showpower 2>&1 | head -60
cd ~/rocshmem-lat
export OMPI=~/rocshmem-deps/ompi RS=~/rocshmem-gfx1201-1010-install
/opt/rocm/bin/hipcc -c -fgpu-rdc -x hip latbench.cc -I/opt/rocm/include -I$RS/include -I$OMPI/include --offload-arch=gfx1201 --offload-arch=gfx1010 -o latbench.o 2>&1 | tail -5
echo COMPILE_RC=${PIPESTATUS[0]}
/opt/rocm/bin/hipcc -fgpu-rdc --hip-link latbench.o -o latbench $RS/lib/librocshmem.a $OMPI/lib/libmpi.so -L/opt/rocm/lib -lamdhip64 -lhsa-runtime64 2>&1 | tail -5
echo LINK_RC=${PIPESTATUS[0]}
export PATH=~/rocshmem-deps/ompi/bin:~/rocshmem-deps/ucx/bin:$PATH
export LD_LIBRARY_PATH=~/rocshmem-deps/ompi/lib:~/rocshmem-deps/ucx/lib:/opt/rocm/lib:$LD_LIBRARY_PATH
echo "===== BENCH RUN ====="
timeout 3000 ~/rocshmem-deps/ompi/bin/mpirun -np 2 --oversubscribe ./latbench 2>&1 | tee bench1.log
echo BENCH_RC=${PIPESTATUS[0]}
echo "===== CLOCKS AFTER ====="
/opt/rocm/bin/rocm-smi --showproductname --showclock --showtemp --showpower 2>&1 | head -60
"""
open("~/rocshmem-lat/run_bench.sh","w").write(SCRIPT)
out, rc = run("bash ~/rocshmem-lat/run_bench.sh 2>&1", timeout=3600)
print(out[-9000:])
print("[done] shmemlat-03-bench")
import time; print("CAPTURE_HOLD", flush=True); time.sleep(20)
