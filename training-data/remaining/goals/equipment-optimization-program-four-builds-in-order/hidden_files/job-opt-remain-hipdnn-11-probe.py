import subprocess, os
os.nice(10)
SRC = r'''
#include <hip/hip_runtime.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstring>
typedef int hipdnnStatus_t;
typedef void* hipdnnHandle_t;
int main(int argc, char** argv) {
    int dev = atoi(argv[1]); const char* expect = argv[2];
    if (hipSetDevice(dev) != hipSuccess) { printf("SETDEVICE_FAIL\n"); return 2; }
    hipDeviceProp_t p; if (hipGetDeviceProperties(&p, dev) != hipSuccess) { printf("PROPS_FAIL\n"); return 2; }
    printf("DEVICE name=%s arch=%s\n", p.name, p.gcnArchName);
    if (!strstr(p.name, expect)) { printf("NAME_ASSERT_FAIL expected substring %s\n", expect); return 3; }
    void* h = dlopen("~/hipdnn-gfx1201-1010-install/lib/libhipdnn_backend.so", RTLD_NOW);
    if (!h) { printf("DLOPEN_FAIL %s\n", dlerror()); return 4; }
    printf("DLOPEN_OK\n");
    auto create = (hipdnnStatus_t(*)(hipdnnHandle_t*))dlsym(h, "hipdnnCreate");
    auto destroy = (hipdnnStatus_t(*)(hipdnnHandle_t))dlsym(h, "hipdnnDestroy");
    if (!create || !destroy) { printf("DLSYM_FAIL\n"); return 5; }
    hipdnnHandle_t handle = nullptr;
    hipdnnStatus_t st = create(&handle);
    printf("hipdnnCreate st=%d handle=%p\n", (int)st, handle);
    if (st != 0) return 6;
    st = destroy(handle);
    printf("hipdnnDestroy st=%d\n", (int)st);
    printf("PROBE_PASS\n");
    return 0;
}
'''
def run(cmd, timeout=600, env=None):
    e = dict(os.environ); e.update(env or {})
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
    return (r.stdout + r.stderr).strip(), r.returncode
os.makedirs(os.path.expanduser("~/hipdnn-grade"), exist_ok=True)
open(os.path.expanduser("~/hipdnn-grade/probe.cpp"), "w").write(SRC)
out, rc = run("/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 --offload-arch=gfx1010 ~/hipdnn-grade/probe.cpp -o ~/hipdnn-grade/probe -ldl 2>&1; echo COMPILE_RC=$?")
print(out[-800:])
for dev, expect in [(0, "9070"), (1, "5700")]:
    if dev == 1:
        out2, _ = run("echo 2>/dev/null; sudo -n sh -c 'echo on > /sys/bus/pci/devices/0000:07:00.0/power/control; echo on > /sys/bus/pci/devices/0000:07:00.1/power/control' ; cat /sys/bus/pci/devices/0000:07:00.0/power/control /sys/bus/pci/devices/0000:07:00.1/power/control")
        print("POWER_CONTROL", out2)
    out, rc = run(f"~/hipdnn-grade/probe {dev} {expect}; echo RUN_RC=$?")
    print(f"--- chip dev={dev} expect={expect} ---")
    print(out)
print("[done] hipdnn-probe")
import time; print("HOLD", flush=True); time.sleep(20)
