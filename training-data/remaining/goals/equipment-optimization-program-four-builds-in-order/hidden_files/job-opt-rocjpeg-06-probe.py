#!/usr/bin/env python3
# rocJPEG/rocDecode job 06: rocJPEG load probe + API recon.
# - code-object inventory of the built librocjpeg.so
# - installed header: backend enum + core function signatures
# - jpegDecode sample's call sequence (authoritative usage for the grade caller)
# - dlopen + rocJpegCreate probe per card, HIP arch name-asserted in-process
import os, subprocess
os.environ.setdefault("OMP_NUM_THREADS", "8")
try: os.nice(10)
except Exception: pass
def out(s=""): print(s, flush=True)
def hb(s): print(f"[hb] {s}", flush=True)
def run(cmd, timeout=300, env=None):
    e = dict(os.environ); e.update(env or {})
    try:
        r = subprocess.run("set -o pipefail; " + cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash", env=e)
        return r.returncode, ((r.stdout or "") + (r.stderr or "")).strip()
    except Exception as ex:
        return -9, f"ERR {ex}"
PFX = "~/rocjpeg-install"
hb("code objects in librocjpeg.so")
rc, o = run(f"/opt/rocm/bin/roc-obj-ls {PFX}/lib/librocjpeg.so.1.4.0 2>&1 | head -12; echo ---; /opt/rocm/bin/offload-arch 2>/dev/null | head -3")
out(o)
hb("header API recon")
rc, o = run(f"grep -nE 'ROCJPEG_BACKEND|typedef enum' {PFX}/include/rocjpeg/rocjpeg.h | head -12; echo ---; grep -nE 'rocJpeg(Create|Destroy|GetImageInfo|Decode|StreamCreate|StreamParse)' {PFX}/include/rocjpeg/rocjpeg.h | head -14; echo ---; grep -nE 'ROCJPEG_OUTPUT' {PFX}/include/rocjpeg/rocjpeg.h | head -8")
out(o)
hb("sample call sequence")
rc, o = run("ls ~/src/rocJPEG/samples/jpegDecode/; grep -nE 'rocJpeg[A-Z][A-Za-z]+\\(' ~/src/rocJPEG/samples/jpegDecode/*.cpp 2>/dev/null | head -25")
out(o)
hb("write + build probe")
probe = r'''
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <hip/hip_runtime.h>
typedef int RocJpegStatus; typedef void* RocJpegHandle;
typedef RocJpegStatus (*CreateFn)(int, int, RocJpegHandle*);
typedef RocJpegStatus (*DestroyFn)(RocJpegHandle);
int main(int argc, char** argv) {
    hipDeviceProp_t prop; hipError_t he = hipGetDeviceProperties(&prop, 0);
    if (he != hipSuccess) { printf("HIP_ERR %s\n", hipGetErrorString(he)); return 2; }
    printf("DEVICE gcnArchName=%s name=%s\n", prop.gcnArchName, prop.name);
    if (strstr(prop.gcnArchName, argv[1]) == nullptr) { printf("ARCH_ASSERT_FAIL want=%s\n", argv[1]); return 3; }
    void* lib = dlopen(argv[2], RTLD_NOW);
    if (!lib) { printf("DLOPEN_FAIL %s\n", dlerror()); return 4; }
    printf("DLOPEN_OK\n");
    CreateFn create = (CreateFn)dlsym(lib, "rocJpegCreate");
    DestroyFn destroy = (DestroyFn)dlsym(lib, "rocJpegDestroy");
    if (!create || !destroy) { printf("DLSYM_FAIL create=%p destroy=%p\n", (void*)create, (void*)destroy); return 5; }
    for (int backend = 0; backend <= 1; backend++) {
        RocJpegHandle h = nullptr;
        RocJpegStatus st = create(backend, 0, &h);
        printf("CREATE backend=%d status=%d handle=%p\n", backend, (int)st, h);
        if (st == 0 && h) { RocJpegStatus ds = destroy(h); printf("DESTROY status=%d\n", (int)ds); }
    }
    return 0;
}
'''
open("~/rocjpeg-probe.cpp", "w").write(probe)
rc, o = run("/opt/rocm/lib/llvm/bin/amdclang++ -x hip -I/opt/rocm/include ~/rocjpeg-probe.cpp -o ~/rocjpeg-probe -ldl 2>&1 | head -10; ls -la ~/rocjpeg-probe 2>/dev/null || echo PROBE_BUILD_FAILED")
out("== probe build ==\n" + o)
for vis, arch in (("0", "gfx1201"), ("1", "gfx1010")):
    hb(f"probe on {arch} (HIP_VISIBLE_DEVICES={vis})")
    rc, o = run(f"~/rocjpeg-probe {arch} {PFX}/lib/librocjpeg.so.1.4.0 2>&1 | head -10", env={"HIP_VISIBLE_DEVICES": vis, "LD_LIBRARY_PATH": PFX + "/lib:/opt/rocm/lib"})
    out(f"rc={rc}\n" + o)
out("[done] rocjpeg-06-probe")
