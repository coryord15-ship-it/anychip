#!/usr/bin/env python3
import subprocess
def run(c,t=600):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return f"ERR {e}"
print(run(r"""mkdir -p /tmp/stubtest && cd /tmp/stubtest
cat > klib.cpp <<'EOF'
#include <hip/hip_runtime.h>
__global__ void addone(float* x){ x[threadIdx.x]+=1.0f; }
extern "C" int klib_run(float* d){ addone<<<1,32>>>(d); return (int)hipDeviceSynchronize(); }
EOF
cat > main.cpp <<'EOF'
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
extern "C" int klib_run(float*);
__global__ void addone_exe(float* x){ x[threadIdx.x]+=1.0f; }
int main(int argc,char**argv){
  hipSetDevice(1); hipDeviceProp_t p; hipGetDeviceProperties(&p,1); printf("DEV %s %s\n",p.name,p.gcnArchName); fflush(stdout);
  float* d; hipMalloc(&d,32*sizeof(float)); float h[32]={0}; hipMemcpy(d,h,128,hipMemcpyHostToDevice);
  if(argv[1][0]=='e'){ addone_exe<<<1,32>>>(d); printf("EXE_KERNEL sync=%d\n",(int)hipDeviceSynchronize()); }
  else { printf("SO_KERNEL rc=%d\n", klib_run(d)); fflush(stdout); }
  hipMemcpy(h,d,128,hipMemcpyDeviceToHost); printf("VAL %f\n",h[0]); return 0;
}
EOF
/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1010 -fPIC -shared -o libk.so klib.cpp 2>&1 | tail -1
/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1010 -o texe main.cpp -L. -lk -Wl,-rpath,/tmp/stubtest 2>&1 | tail -1
echo "== exe kernel =="; timeout 60 ./texe e; echo rc=$?
echo "== so kernel =="; timeout 60 ./texe s; echo rc=$?
echo "== so kernel xnack variant =="
/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1010:xnack- -fPIC -shared -o libk.so klib.cpp 2>&1 | tail -1
timeout 60 ./texe s; echo rc=$?
""", t=900))
print("[done] stubtest")
