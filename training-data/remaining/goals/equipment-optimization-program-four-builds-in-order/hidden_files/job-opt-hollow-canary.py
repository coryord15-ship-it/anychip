#!/usr/bin/env python3
import subprocess
def run(c,t=300):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return f"ERR {e}"
print("PWR", run("for a in 0000:07:00.0 0000:07:00.1; do echo $a $(cat /sys/bus/pci/devices/$a/power/control); done; ls ~/hunt-libs/canary* 2>/dev/null"))
print("CANARY_OLD", run("timeout 60 ~/hunt-libs/canary 1 5700 2>&1; echo rc=$?; timeout 60 ~/hunt-libs/canary 0 9070 2>&1; echo rc=$?"))
print("STUBTEST_STAGED", run(r"""cat > /tmp/st2.cpp <<'EOF'
#include <hip/hip_runtime.h>
#include <cstdio>
__global__ void addone(float* x){ x[threadIdx.x]+=1.0f; }
int main(){ printf("S0\n"); fflush(stdout); auto e=hipSetDevice(1); printf("SETDEV %d %s\n",(int)e,hipGetErrorString(e)); fflush(stdout);
 float* d=nullptr; e=hipMalloc(&d,128); printf("MALLOC %d %s\n",(int)e,hipGetErrorString(e)); fflush(stdout);
 addone<<<1,32>>>(d); printf("LAUNCH %s\n",hipGetErrorString(hipGetLastError())); fflush(stdout);
 e=hipDeviceSynchronize(); printf("SYNC %d %s\n",(int)e,hipGetErrorString(e)); return 0; }
EOF
/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1010 -o /tmp/st2 /tmp/st2.cpp 2>&1 | tail -1; timeout 60 /tmp/st2; echo rc=$?"""))
print("[done] canary")
