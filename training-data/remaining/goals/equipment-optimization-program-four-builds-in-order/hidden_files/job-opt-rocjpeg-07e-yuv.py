#!/usr/bin/env python3
# rocJPEG/rocDecode job 07e: isolate the decode core from the RGB conversion.
# (a) decode synth444/synth420/mug420 with ROCJPEG_OUTPUT_YUV_PLANAR per card
# (b) software reference in NATIVE YUV via ffmpeg's decoder (no RGB roundtrip)
# (c) per-plane diffs; (d) characterize the RGB delta on the saved PPMs
# (per-channel mean diff + least-squares slope/offset, range-convention test).
import os, subprocess
os.environ.setdefault("OMP_NUM_THREADS", "8")
try: os.nice(10)
except Exception: pass
def out(s=""): print(s, flush=True)
def hb(s): print(f"[hb] {s}", flush=True)
def run(cmd, timeout=600, env=None):
    e = dict(os.environ); e.update(env or {})
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash", env=e)
        return r.returncode, ((r.stdout or "") + (r.stderr or "")).strip()
    except Exception as ex:
        return -9, f"ERR {ex}"
hb("ffmpeg native-YUV references")
rc, o = run("cd ~/rocjpeg-grade && "
            "ffmpeg -v error -y -i synth444.jpg -f rawvideo -pix_fmt yuvj444p synth444-ref.yuv && "
            "ffmpeg -v error -y -i synth420.jpg -f rawvideo -pix_fmt yuvj420p synth420-ref.yuv && "
            "ffmpeg -v error -y -i ~/src/rocJPEG/data/images/mug_420.jpg -f rawvideo -pix_fmt yuvj420p mug420-ref.yuv && "
            "ls -la *.yuv")
out(o)
hb("write + build YUV caller")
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
    // argv: arch_substr jpg_path out_prefix
    hipDeviceProp_t prop; hipError_t he = hipGetDeviceProperties(&prop, 0);
    if (he != hipSuccess) { printf("HIP_ERR\n"); return 2; }
    printf("DEVICE gcnArchName=%s\n", prop.gcnArchName);
    if (!strstr(prop.gcnArchName, argv[1])) { printf("ARCH_ASSERT_FAIL want=%s\n", argv[1]); return 3; }
    FILE* f = fopen(argv[2], "rb"); fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<unsigned char> buf(sz); size_t rd = fread(buf.data(), 1, sz, f); fclose(f);
    RocJpegHandle h; CK(rocJpegCreate(ROCJPEG_BACKEND_HARDWARE, 0, &h));
    RocJpegStreamHandle stream; CK(rocJpegStreamCreate(&stream));
    CK(rocJpegStreamParse(buf.data(), sz, stream));
    uint8_t ncomp = 0; RocJpegChromaSubsampling sub; uint32_t widths[4] = {0}, heights[4] = {0};
    CK(rocJpegGetImageInfo(h, stream, &ncomp, &sub, widths, heights));
    printf("INFO ncomp=%d subsampling=%d", ncomp, (int)sub);
    for (int i = 0; i < ncomp; i++) printf(" comp%d=%ux%u", i, widths[i], heights[i]);
    printf("\n");
    RocJpegDecodeParams params; memset(&params, 0, sizeof(params));
    params.output_format = ROCJPEG_OUTPUT_YUV_PLANAR;
    RocJpegImage img; memset(&img, 0, sizeof(img));
    void* dev[4] = {nullptr, nullptr, nullptr, nullptr};
    for (int i = 0; i < ncomp; i++) {
        hipError_t e = hipMalloc(&dev[i], (size_t)widths[i] * heights[i]);
        if (e != hipSuccess) { printf("HIPMALLOC_FAIL comp%d\n", i); return 11; }
        img.channel[i] = (unsigned char*)dev[i]; img.pitch[i] = widths[i];
    }
    CK(rocJpegDecode(h, stream, &params, &img));
    hipDeviceSynchronize();
    for (int i = 0; i < ncomp; i++) {
        std::vector<unsigned char> host((size_t)widths[i] * heights[i]);
        hipMemcpy(host.data(), dev[i], host.size(), hipMemcpyDeviceToHost);
        std::string p = std::string(argv[3]) + ".plane" + std::to_string(i);
        FILE* o = fopen(p.c_str(), "wb"); fwrite(host.data(), 1, host.size(), o); fclose(o);
        printf("PLANE %d %ux%u -> %s\n", i, widths[i], heights[i], p.c_str());
        hipFree(dev[i]);
    }
    rocJpegStreamDestroy(stream); rocJpegDestroy(h);
    printf("YUV_DECODE_OK\n");
    return 0;
}
'''
open("~/rocjpeg-yuv.cpp", "w").write(caller)
rc, o = run("/opt/rocm/lib/llvm/bin/amdclang++ -x hip -I~/rocjpeg-install/include -I/opt/rocm/include ~/rocjpeg-yuv.cpp -o ~/rocjpeg-yuv-bin -L~/rocjpeg-install/lib -lrocjpeg -Wl,-rpath,~/rocjpeg-install/lib 2>&1 | grep -E 'error' | head -10; ls -la ~/rocjpeg-yuv-bin 2>/dev/null || echo YUV_BUILD_FAILED")
out("== yuv caller build ==\n" + o)
cmp_py = r'''
import sys
import numpy as np
def planes(path, dims):
    data = np.fromfile(path, dtype=np.uint8)
    out, off = [], 0
    for (w, h) in dims:
        n = w * h
        out.append(data[off:off+n].reshape(h, w).astype(np.int16)); off += n
    assert off == data.size, (off, data.size)
    return out
name, arch = sys.argv[1], sys.argv[2]
dims_map = {"synth444": [(256,192),(256,192),(256,192)], "synth420": [(256,192),(128,96),(128,96)], "mug420": [(3840,2160),(1920,1080),(1920,1080)]}
dims = dims_map[name]
ref = planes(f"~/rocjpeg-grade/{name}-ref.yuv", dims)
for i, (w, h) in enumerate(dims):
    gpu = np.fromfile(f"~/rocjpeg-grade/{name}-{arch}.plane{i}", dtype=np.uint8)
    assert gpu.size == w*h, (name, i, gpu.size, w*h)
    gpu = gpu.reshape(h, w).astype(np.int16)
    d = np.abs(gpu - ref[i])
    print(f"PLANE{i} mean={d.mean():.4f} max={d.max()} pct_exact={(d==0).mean()*100:.2f}")
'''
open("~/rocjpeg-yuvcmp.py", "w").write(cmp_py)
PFX = "~/rocjpeg-install"
for vis, arch in (("0", "gfx1201"), ("1", "gfx1010")):
    for name, jpg in (("synth444", "~/rocjpeg-grade/synth444.jpg"),
                      ("synth420", "~/rocjpeg-grade/synth420.jpg"),
                      ("mug420", "~/src/rocJPEG/data/images/mug_420.jpg")):
        hb(f"yuv grade {arch} {name}")
        rc, o = run(f"~/rocjpeg-yuv-bin {arch} {jpg} ~/rocjpeg-grade/{name}-{arch} 2>&1", env={"HIP_VISIBLE_DEVICES": vis, "LD_LIBRARY_PATH": PFX + "/lib:/opt/rocm/lib"})
        out(f"rc={rc}\n" + o)
        if rc == 0:
            rc, o = run(f"python3 ~/rocjpeg-yuvcmp.py {name} {arch}")
            out(o)
hb("characterize the RGB delta (synth444, both cards' saved PPMs)")
char_py = r'''
import numpy as np
def read_ppm(p):
    with open(p, "rb") as f:
        assert f.readline().strip() == b"P6"
        line = f.readline()
        while line.startswith(b"#"): line = f.readline()
        w, h = map(int, line.split()); int(f.readline())
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(h, w, 3).astype(np.float64)
ref = read_ppm("~/rocjpeg-grade/synth444.ppm")
for arch in ("gfx1201", "gfx1010"):
    gpu = read_ppm(f"~/rocjpeg-grade/synth444-{arch}.ppm")
    print(arch)
    for c, nm in enumerate("RGB"):
        g = gpu[:, :, c].ravel(); r = ref[:, :, c].ravel()
        A = np.vstack([r, np.ones_like(r)]).T
        slope, off = np.linalg.lstsq(A, g, rcond=None)[0]
        print(f"  ch{nm}: gpu_mean={g.mean():.2f} ref_mean={r.mean():.2f} meandiff={(g-r).mean():+.3f} fit gpu={slope:.4f}*ref{off:+.2f}")
'''
open("~/rocjpeg-rgbchar.py", "w").write(char_py)
rc, o = run("python3 ~/rocjpeg-rgbchar.py")
out(o)
out("[done] rocjpeg-07e-yuv")
