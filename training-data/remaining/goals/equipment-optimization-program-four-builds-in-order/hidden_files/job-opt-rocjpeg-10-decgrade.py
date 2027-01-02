#!/usr/bin/env python3
# rocJPEG/rocDecode job 10: rocDecode load probe + functional grade.
# - dlopen/dlsym probe of librocdecode.so (load isolation)
# - build the repo's videoDecode sample against the side prefix
# - per card (HIP_VISIBLE_DEVICES-masked + arch name-asserted in the same job):
#   decode 30 frames of the repo's H.264 test stream, dump NV12
# - reference: ffmpeg software decode to NV12; per-frame byte diffs in order
import os, subprocess
os.environ.setdefault("OMP_NUM_THREADS", "8")
try: os.nice(10)
except Exception: pass
def out(s=""): print(s, flush=True)
def hb(s): print(f"[hb] {s}", flush=True)
def run(cmd, timeout=900, env=None):
    e = dict(os.environ); e.update(env or {})
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash", env=e)
        return r.returncode, ((r.stdout or "") + (r.stderr or "")).strip()
    except Exception as ex:
        return -9, f"ERR {ex}"
PFX = "~/rocdecode-install"
hb("dlopen probe")
probe = r'''
#include <cstdio>
#include <dlfcn.h>
int main(int argc, char** argv) {
    void* lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) { printf("DLOPEN_FAIL %s\n", dlerror()); return 4; }
    printf("DLOPEN_OK\n");
    const char* syms[] = {"rocDecCreateDecoder", "rocDecDestroyDecoder", "rocDecDecodeFrame", "rocDecGetVideoFrame", "rocDecCreateVideoParser"};
    for (auto s : syms) { void* p = dlsym(lib, s); printf("SYM %s = %p\n", s, p); if (!p) return 5; }
    printf("PROBE_OK\n");
    return 0;
}
'''
open("~/rocdecode-probe.cpp", "w").write(probe)
rc, o = run("g++ ~/rocdecode-probe.cpp -o ~/rocdecode-probe -ldl 2>&1 | grep -E 'error' | head -5; ~/rocdecode-probe " + PFX + "/lib/librocdecode.so.1.7.0", env={"LD_LIBRARY_PATH": PFX + "/lib:/opt/rocm/lib"})
out(f"rc={rc}\n" + o)
hb("arch printer")
archp = r'''
#include <cstdio>
#include <hip/hip_runtime.h>
int main() { hipDeviceProp_t p; hipError_t e = hipGetDeviceProperties(&p, 0); if (e) { printf("HIP_ERR\n"); return 1; } printf("ARCH %s | %s\n", p.gcnArchName, p.name); return 0; }
'''
open("~/archprint.cpp", "w").write(archp)
rc, o = run("/opt/rocm/lib/llvm/bin/amdclang++ -x hip ~/archprint.cpp -o ~/archprint 2>&1 | grep -E 'error' | head -3; ls ~/archprint")
out(o)
hb("build videoDecode sample")
rc, o = run(f"rm -rf ~/rocdecode-sample-build; cmake -S ~/src/rocDecode/samples/videoDecode -B ~/rocdecode-sample-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH='{PFX};/opt/rocm' > ~/rocdecode-sample.log 2>&1; echo CFG_RC=$?; tail -5 ~/rocdecode-sample.log")
out(o)
rc, o = run(f"cmake --build ~/rocdecode-sample-build -j8 >> ~/rocdecode-sample.log 2>&1; echo BUILD_RC=$?; grep -n -m2 'error:' ~/rocdecode-sample.log | head -4; ls -la ~/rocdecode-sample-build/videodecode 2>/dev/null || echo SAMPLE_BUILD_FAILED")
out(o)
hb("ffmpeg NV12 reference (first 30 frames)")
rc, o = run("ffmpeg -v error -y -i ~/src/rocDecode/data/videos/AMD_driving_virtual_20-H264.mp4 -frames:v 30 -f rawvideo -pix_fmt nv12 ~/rocdecode-grade-ref.nv12 && ls -la ~/rocdecode-grade-ref.nv12")
out(o)
cmp_py = r'''
import sys
import numpy as np
FS = 2048 * 1024 * 3 // 2
gpu = np.fromfile(sys.argv[1], dtype=np.uint8)
ref = np.fromfile(sys.argv[2], dtype=np.uint8)
n = min(gpu.size // FS, ref.size // FS, 30)
print(f"frames available gpu={gpu.size//FS} ref={ref.size//FS} comparing={n}")
tot_exact = 0
for i in range(n):
    g = gpu[i*FS:(i+1)*FS].astype(np.int16); r = ref[i*FS:(i+1)*FS].astype(np.int16)
    d = np.abs(g - r)
    ex = (d == 0).mean() * 100
    tot_exact += ex
    if i < 5 or d.max() > 2: print(f"frame{i}: mean={d.mean():.4f} max={d.max()} pct_exact={ex:.2f}")
print(f"avg pct_exact over {n} frames = {tot_exact/max(n,1):.2f}")
'''
open("~/rocdecode-cmp.py", "w").write(cmp_py)
for vis, arch in (("0", "gfx1201"), ("1", "gfx1010")):
    hb(f"rocDecode grade on {arch}")
    rc, o = run("~/archprint", env={"HIP_VISIBLE_DEVICES": vis})
    out("arch check: " + o)
    if arch not in o:
        out(f"ARCH_ASSERT_FAIL for {arch}; skipping")
        continue
    outf = f"~/rocdecode-grade-{arch}.nv12"
    rc, o = run(f"~/rocdecode-sample-build/videodecode -i ~/src/rocDecode/data/videos/AMD_driving_virtual_20-H264.mp4 -o {outf} -d 0 -f 30 2>&1 | tail -12", timeout=600, env={"HIP_VISIBLE_DEVICES": vis, "LD_LIBRARY_PATH": PFX + "/lib:/opt/rocm/lib"})
    out(f"sample rc={rc}\n" + o)
    rc, o = run(f"ls -la {outf} 2>/dev/null; python3 ~/rocdecode-cmp.py {outf} ~/rocdecode-grade-ref.nv12")
    out(o)
out("[done] rocjpeg-10-decgrade")
