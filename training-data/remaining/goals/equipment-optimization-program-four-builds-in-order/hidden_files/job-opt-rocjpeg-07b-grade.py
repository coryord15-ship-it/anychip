#!/usr/bin/env python3
# rocJPEG/rocDecode job 07b: rocJPEG functional grade.
# Per card (arch name-asserted): decode 3 JPEGs with the HARDWARE backend,
# ROCJPEG_OUTPUT_RGB, and compare pixels vs PIL (libjpeg) reference decode.
# Images: synthetic 256x192 pattern as 4:4:4 and 4:2:0 (PIL-generated, known
# content) + the repo's real photo data/images/mug_420.jpg.
import os, subprocess
os.environ.setdefault("OMP_NUM_THREADS", "8")
try: os.nice(10)
except Exception: pass
def out(s=""): print(s, flush=True)
def hb(s): print(f"[hb] {s}", flush=True)
def run(cmd, timeout=600, env=None):
    e = dict(os.environ); e.update(env or {})
    try:
        r = subprocess.run("set -o pipefail; " + cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash", env=e)
        return r.returncode, ((r.stdout or "") + (r.stderr or "")).strip()
    except Exception as ex:
        return -9, f"ERR {ex}"
H = "~/rocjpeg-install/include/rocjpeg/rocjpeg.h"
hb("header structs + utils pitch logic")
rc, o = run("sed -n '100,175p' " + H + "; echo ===UTILS===; grep -n -A55 'GetChannelPitchAndSizes' ~/src/rocJPEG/samples/rocjpeg_samples_utils.h | head -60")
out(o)
hb("generate test images + PIL references")
gen = r'''
from PIL import Image
import numpy as np, os
os.makedirs("~/rocjpeg-grade", exist_ok=True)
w, h = 256, 192
x = np.linspace(0, 255, w, dtype=np.uint8)
img = np.zeros((h, w, 3), dtype=np.uint8)
img[:, :, 0] = x[None, :]
img[:, :, 1] = np.linspace(0, 255, h, dtype=np.uint8)[:, None]
img[:, :, 2] = ((np.indices((h, w)).sum(axis=0) // 16) % 2) * 200
img[40:90, 170:230] = [20, 180, 90]
img[120:170, 30:90] = [230, 40, 160]
im = Image.fromarray(img, "RGB")
im.save("~/rocjpeg-grade/synth444.jpg", quality=95, subsampling=0)
im.save("~/rocjpeg-grade/synth420.jpg", quality=95, subsampling=2)
for name in ("synth444", "synth420"):
    ref = Image.open(f"~/rocjpeg-grade/{name}.jpg").convert("RGB")
    ref.save(f"~/rocjpeg-grade/{name}.ppm")
    print(name, "ref size", ref.size)
ref = Image.open("~/src/rocJPEG/data/images/mug_420.jpg").convert("RGB")
ref.save("~/rocjpeg-grade/mug420.ppm")
print("mug420 ref size", ref.size)
'''
open("~/rocjpeg-grade-gen.py", "w").write(gen)
rc, o = run("python3 ~/rocjpeg-grade-gen.py")
out(o)
hb("write + build grade caller")
caller = r'''
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <hip/hip_runtime.h>
#include "rocjpeg/rocjpeg.h"
#define CK(x) do { RocJpegStatus s = (x); if (s != ROCJPEG_STATUS_SUCCESS) { printf("FAIL %s -> %d %s\n", #x, (int)s, rocJpegGetErrorName(s)); return 10; } } while(0)
int main(int argc, char** argv) {
    // argv: arch_substr jpg_path out_ppm_path
    hipDeviceProp_t prop; hipGetDeviceProperties(&prop, 0);
    printf("DEVICE gcnArchName=%s\n", prop.gcnArchName);
    if (!strstr(prop.gcnArchName, argv[1])) { printf("ARCH_ASSERT_FAIL want=%s\n", argv[1]); return 3; }
    FILE* f = fopen(argv[2], "rb"); fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<unsigned char> buf(sz); fread(buf.data(), 1, sz, f); fclose(f);
    RocJpegHandle h; CK(rocJpegCreate(ROCJPEG_BACKEND_HARDWARE, 0, &h));
    RocJpegStreamHandle stream; CK(rocJpegStreamCreate(&stream));
    CK(rocJpegStreamParse(buf.data(), sz, stream));
    uint8_t ncomp = 0; RocJpegChromaSubsampling sub; uint32_t widths[4] = {0}, heights[4] = {0};
    CK(rocJpegGetImageInfo(h, stream, &ncomp, &sub, widths, heights));
    uint32_t w = widths[0], hh = heights[0];
    printf("INFO ncomp=%d subsampling=%d w=%u h=%u\n", ncomp, (int)sub, w, hh);
    RocJpegDecodeParams params; memset(&params, 0, sizeof(params));
    params.output_format = ROCJPEG_OUTPUT_RGB;
    RocJpegImage img; memset(&img, 0, sizeof(img));
    void* dev = nullptr; hipMalloc(&dev, (size_t)w * hh * 3);
    img.channel[0] = (unsigned char*)dev; img.pitch[0] = w * 3;
    CK(rocJpegDecode(h, stream, &params, &img));
    hipDeviceSynchronize();
    std::vector<unsigned char> host((size_t)w * hh * 3);
    hipMemcpy(host.data(), dev, host.size(), hipMemcpyDeviceToHost);
    FILE* o = fopen(argv[3], "wb");
    fprintf(o, "P6\n%u %u\n255\n", w, hh);
    fwrite(host.data(), 1, host.size(), o); fclose(o);
    printf("DECODE_OK wrote %s (%u x %u RGB)\n", argv[3], w, hh);
    hipFree(dev); rocJpegStreamDestroy(stream); rocJpegDestroy(h);
    return 0;
}
'''
open("~/rocjpeg-grade.cpp", "w").write(caller)
rc, o = run("/opt/rocm/lib/llvm/bin/amdclang++ -x hip -I~/rocjpeg-install/include -I/opt/rocm/include ~/rocjpeg-grade.cpp -o ~/rocjpeg-grade-bin -L~/rocjpeg-install/lib -lrocjpeg -Wl,-rpath,~/rocjpeg-install/lib 2>&1 | head -15; ls -la ~/rocjpeg-grade-bin 2>/dev/null || echo GRADE_BUILD_FAILED")
out("== grade caller build ==\n" + o)
cmp_py = r'''
import sys
import numpy as np
def read_ppm(p):
    with open(p, "rb") as f:
        assert f.readline().strip() == b"P6"
        line = f.readline()
        while line.startswith(b"#"): line = f.readline()
        w, h = map(int, line.split())
        assert int(f.readline()) == 255
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(h, w, 3).astype(np.int16)
a = read_ppm(sys.argv[1]); b = read_ppm(sys.argv[2])
print("shapes gpu", a.shape, "ref", b.shape)
if a.shape != b.shape: print("SHAPE_MISMATCH"); sys.exit(0)
d = np.abs(a - b)
px = d.max(axis=2)
print(f"DIFF mean={d.mean():.4f} max={d.max()} pct_exact={(px==0).mean()*100:.2f} pct_gt2={(px>2).mean()*100:.3f} pct_gt8={(px>8).mean()*100:.4f}")
'''
open("~/rocjpeg-cmp.py", "w").write(cmp_py)
PFX = "~/rocjpeg-install"
for vis, arch in (("0", "gfx1201"), ("1", "gfx1010")):
    for name, jpg in (("synth444", "~/rocjpeg-grade/synth444.jpg"),
                      ("synth420", "~/rocjpeg-grade/synth420.jpg"),
                      ("mug420", "~/src/rocJPEG/data/images/mug_420.jpg")):
        hb(f"grade {arch} {name}")
        outp = f"~/rocjpeg-grade/{name}-{arch}.ppm"
        rc, o = run(f"~/rocjpeg-grade-bin {arch} {jpg} {outp} 2>&1 | head -8", env={"HIP_VISIBLE_DEVICES": vis, "LD_LIBRARY_PATH": PFX + "/lib:/opt/rocm/lib"})
        out(f"rc={rc}\n" + o)
        ref = "~/rocjpeg-grade/" + ("mug420.ppm" if name == "mug420" else f"{name}.ppm")
        if rc == 0:
            rc, o = run(f"python3 ~/rocjpeg-cmp.py {outp} {ref}")
            out(o)
out("[done] rocjpeg-07b-grade")
