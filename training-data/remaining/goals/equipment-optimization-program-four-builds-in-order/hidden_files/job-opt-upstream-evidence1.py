#!/usr/bin/env python3
import subprocess, time
def run(c, t=600):
    try:
        r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t)
        return (r.stdout + r.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
print("[hb] opt-upstream-evidence1 start", flush=True)
print("PWR", run("for a in 0000:07:00.0 0000:07:00.1; do echo on | sudo -n tee /sys/bus/pci/devices/$a/power/control >/dev/null 2>&1; echo \"$a control=$(cat /sys/bus/pci/devices/$a/power/control)\"; done"))
print("NAME_ASSERT", run("/opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:|Marketing Name|gfx1010' | head -40"))
print("=== VERSIONS ===")
print("UNAME", run("uname -a"))
print("ROCM_INFO_VERSION", run("cat /opt/rocm/.info/version 2>/dev/null; cat /opt/rocm-7.2.4/.info/version 2>/dev/null"))
print("HIPCONFIG", run("/opt/rocm/bin/hipconfig --version 2>&1; /opt/rocm/bin/hipcc --version 2>&1 | head -3"))
print("ROCMINFO_HEAD", run("/opt/rocm/bin/rocminfo 2>&1 | head -30"))
print("HSA_SONAME", run("ls -l /opt/rocm/lib/libhsa-runtime64.so* /opt/rocm-7.2.4/lib/libhsa-runtime64.so* 2>/dev/null; readlink -f /opt/rocm/lib/libhsa-runtime64.so 2>/dev/null"))
print("HSA_STRINGS_VER", run("strings /opt/rocm/lib/libhsa-runtime64.so.1 2>/dev/null | grep -i -E '^[0-9]+\\.[0-9]+\\.[0-9]+$|rocr|HSA runtime version' | head -20"))
print("AMDGPU_MOD", run("modinfo amdgpu 2>/dev/null | grep -E '^(version|srcversion|vermagic):'; cat /sys/module/amdgpu/version 2>/dev/null; lsmod | grep amdgpu"))
print("DKMS", run("ls /sys/module/amdgpu/drivers/ 2>/dev/null; cat /sys/class/drm/card*/device/driver/module/version 2>/dev/null | head -3"))
print("[hb] versions done", flush=True)
print("=== STUB GDB ===")
stub = r'''cat > /tmp/st2.cpp <<'EOF'
#include <hip/hip_runtime.h>
#include <cstdio>
__global__ void addone(float* x){ x[threadIdx.x]+=1.0f; }
int main(){ printf("S0\n"); fflush(stdout); auto e=hipSetDevice(1); printf("SETDEV %d %s\n",(int)e,hipGetErrorString(e)); fflush(stdout);
 float* d=nullptr; e=hipMalloc(&d,128); printf("MALLOC %d %s\n",(int)e,hipGetErrorString(e)); fflush(stdout);
 addone<<<1,32>>>(d); printf("LAUNCH %s\n",hipGetErrorString(hipGetLastError())); fflush(stdout);
 e=hipDeviceSynchronize(); printf("SYNC %d %s\n",(int)e,hipGetErrorString(e)); return 0; }
EOF
/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1010 -o /tmp/st2 /tmp/st2.cpp 2>&1 | tail -1
echo "== plain run =="; timeout 60 /tmp/st2; echo rc=$?
echo "== gdb run =="
gdb -batch -ex run -ex bt --args /tmp/st2 2>&1 | tail -40'''
print(run(stub, t=900))
print("[hb] stub gdb done", flush=True)
print("=== ROCSPARSE STATE ===")
print("SPARSE_OBJLS", run("/opt/rocm/bin/roc-obj-ls ~/rocsparse-gfx1010-install/lib/librocsparse.so.1 2>/dev/null | grep -o 'gfx[0-9]*' | sort | uniq -c; ls -l ~/rocsparse-gfx1010-install/lib/librocsparse.so.1; ls ~/hollow-libs/grade-rocsparse/ 2>/dev/null"))
print("SPARSE_LDD", run("ldd ~/hollow-libs/grade-rocsparse/sparse 2>/dev/null | grep -i -E 'sparse|rocblas|amdhip'"))
print("SPARSE_GDB_EXISTING", run("cd ~/hollow-libs/grade-rocsparse && timeout 300 gdb -batch -ex run -ex bt --args ./sparse 1 5700 run1 2>&1 | tail -45", t=400))
print("[done] opt-upstream-evidence1")
