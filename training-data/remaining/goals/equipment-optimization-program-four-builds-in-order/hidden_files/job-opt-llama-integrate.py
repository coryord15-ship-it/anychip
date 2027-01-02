#!/usr/bin/env python3
import os, subprocess, time, json, sys
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=300):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as e:
        return -9, f"TIMEOUT {e}"
hb("integrate start")
rc,o=run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; echo \"$d control=$(cat $d/power/control)\"; fi; done")
out("PWR "+o.strip().replace("\n"," | "))
# flip llama item1 done, item2 running
p="~/joe-link/opt-llama-phases.json"
d=json.load(open(p)); d["items"][1]["state"]="done"; d["items"][1]["note"]="Hook ggml_cuda_mul_mat_vec_q in mmvq.cu before generic q8_1 quantize+switch; gate: HIP+RDNA1+Q8_0+F32 src1+single column+contiguous+K%32==0+M%8==0+warp32, env GGML_B8X2_GEMV=0 -> stock. Fallback: any condition fails -> stock path unchanged. Prefill stays stock."
d["items"][2]["state"]="running"; d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d,open(p,"w"),indent=1)
out("FLIP ok")
# check pool_alloc semantics + build-hip cache keys
rc,o=run("grep -rn 'ggml_cuda_pool_alloc<' ~/src/llama.cpp/ggml/src/ggml-cuda/*.cu ~/src/llama.cpp/ggml/src/ggml-cuda/*.cuh | grep -v 'pool_alloc<char>' | head -8; grep -n 'class ggml_cuda_pool_alloc\\|struct ggml_cuda_pool_alloc' -A12 ~/src/llama.cpp/ggml/src/ggml-cuda/common.cuh | head -25")
out("POOL "+o[:2500])
rc,o=run("grep -E 'CMAKE_BUILD_TYPE:|LLAMA_CURL|GGML_NATIVE|CMAKE_CXX_COMPILER:|CMAKE_C_COMPILER:|ROCM_PATH|HIP_PATH|CMAKE_PREFIX_PATH' ~/src/llama.cpp/build-hip/CMakeCache.txt | head -15")
out("CACHE "+o[:1500])

PATCH = r'''
import re, sys
path = "~/src/llama.cpp/ggml/src/ggml-cuda/mmvq.cu"
src = open(path).read()
orig = src
# backup handled by caller (cp)
# 1) includes after first #include line
if "b8x2_block" not in src:
    kernel = r"""
// ==== OPT BUILD 1 (Dec 14, 2026): B8-X2 packed GEMV for Q8_0 on RDNA1/gfx1010 ====
// Proven kernel ported verbatim-in-math from ~/hip-kernel/b5/b8x2_lib_b5.cpp
// (gemv_v4_ldg, ~320 GB/s, B1-B5 FP64-graded). block layout is byte-identical
// to ggml block_q8_0 (34 B: half scale + 32 int8). Hardware dot4 returns zeros
// on gfx1010 (B2 record), so the dot uses the proven scalar signed-byte MAC.
#ifdef GGML_USE_HIP
struct b8x2_block {
    ggml_half d;
    int8_t    qs[32];
};
struct b8x2_blocka {
    ggml_half d;
    ggml_half s;
    int8_t    qs[32];
};
static_assert(sizeof(b8x2_block) == 34, "b8x2_block must match block_q8_0");
static_assert(sizeof(b8x2_blocka) == 36, "b8x2_blocka size");
static __device__ __forceinline__ int b8x2_dp4a_(int a, int b, int c) {
    int r = c;
    r += ((a << 24) >> 24)       * ((b << 24) >> 24);
    r += (((a >> 8) << 24) >> 24)  * (((b >> 8) << 24) >> 24);
    r += (((a >> 16) << 24) >> 24) * (((b >> 16) << 24) >> 24);
    r += (a >> 24)               * (b >> 24);
    return r;
}
__global__ void b8x2_quantize_act_kernel(const float * __restrict__ X, b8x2_blocka * __restrict__ Xq, int K) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    const int nb = K / 32;
    if (b >= nb) {
        return;
    }
    const float * s = X + (size_t) b * 32;
    float mx = 0.0f, sum = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float v = s[i];
        mx = fmaxf(mx, fabsf(v));
        sum += v;
    }
    b8x2_blocka out;
    out.d = __float2half(mx / 127.0f);
    out.s = __float2half(sum);
    const float dd = __half2float(out.d);
    for (int i = 0; i < 32; ++i) {
        int q = (dd > 0) ? (int) lrintf(s[i] / dd) : 0;
        q = q > 127 ? 127 : (q < -127 ? -127 : q);
        out.qs[i] = (int8_t) q;
    }
    Xq[b] = out;
}
__global__ void b8x2_gemv_v4_ldg(const b8x2_block * __restrict__ W, const b8x2_blocka * __restrict__ X,
                                 float * __restrict__ Y, int K) {
    const int row  = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    const int lane = threadIdx.x % 32;
    const int nb   = K / 32;
    float acc = 0.0f;
    const b8x2_block * wrow = W + (size_t) row * nb;
    for (int b = lane; b < nb; b += 32) {
        const b8x2_block &  wb = wrow[b];
        const b8x2_blocka & xb = X[b];
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int wv = __ldg((const int *) (wb.qs + 4 * j));
            const int xv = __ldg((const int *) (xb.qs + 4 * j));
            sumi = b8x2_dp4a_(wv, xv, sumi);
        }
        acc += __half2float(wb.d) * __half2float(xb.d) * (float) sumi;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor(acc, off);
    }
    if (lane == 0) {
        Y[row] = acc;
    }
}
#endif // GGML_USE_HIP
// ==== end OPT BUILD 1 kernel ====

"""
    anchor = "typedef float (*vec_dot_q_cuda_t)"
    assert src.count(anchor) == 1, "kernel anchor count"
    src = src.replace(anchor, kernel + anchor, 1)
    # includes for getenv/strcmp/fprintf
    first_inc = src.index("#include")
    eol = src.index("\n", first_inc)
    src = src[:eol+1] + "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n" + src[eol+1:]
    # 2) dispatch hook
    hook_anchor = "    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;\n    float         *  dst_d =       (float         *)  dst->data;"
    assert src.count(hook_anchor) == 1, "hook anchor count"
    hook = hook_anchor + r"""

    // OPT BUILD 1: B8-X2 packed GEMV fast path (gfx1010/RDNA1, Q8_0, single column).
    // Any gate failure falls through to the stock MMVQ path below, unchanged.
#ifdef GGML_USE_HIP
    {
        static const bool b8x2_off = []() {
            const char * e = getenv("GGML_B8X2_GEMV");
            return e && strcmp(e, "0") == 0;
        }();
        static const bool b8x2_dbg = []() {
            const char * e = getenv("GGML_B8X2_DEBUG");
            return e && strcmp(e, "0") != 0;
        }();
        const int cc_b8x2 = ggml_cuda_info().devices[ctx.device].cc;
        if (!b8x2_off && GGML_CUDA_CC_IS_RDNA1(cc_b8x2) && !ids && !fusion &&
                src0->type == GGML_TYPE_Q8_0 && src1->type == GGML_TYPE_F32 &&
                ne11 == 1 && ne12 == 1 && ne13 == 1 && ne02 == 1 && ne03 == 1 &&
                (ne00 % 32) == 0 && (ne01 % 8) == 0 &&
                ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
                ggml_cuda_info().devices[ctx.device].warp_size == 32) {
            const int64_t nb_b8x2 = ne00 / 32;
            ggml_cuda_pool_alloc<b8x2_blocka> xq_b8x2(ctx.pool(), nb_b8x2);
            b8x2_quantize_act_kernel<<<(unsigned) ((nb_b8x2 + 255) / 256), 256, 0, stream>>>(
                (const float *) src1->data, xq_b8x2.get(), (int) ne00);
            b8x2_gemv_v4_ldg<<<(unsigned) (ne01 / 8), 256, 0, stream>>>(
                (const b8x2_block *) src0->data, xq_b8x2.get(), dst_d, (int) ne00);
            if (b8x2_dbg) {
                static int b8x2_hits = 0;
                if (++b8x2_hits <= 3) {
                    fprintf(stderr, "B8X2_GEMV hit %d M=%lld K=%lld\n", b8x2_hits, (long long) ne01, (long long) ne00);
                }
            }
            return;
        }
    }
#endif // GGML_USE_HIP
"""
    src = src.replace(hook_anchor, hook, 1)
    open(path, "w").write(src)
    print("PATCH OK delta_bytes", len(src) - len(orig))
else:
    print("PATCH SKIP already present")
'''
open("/tmp/patch_b8x2.py","w").write(PATCH)
rc,o=run("cp ~/src/llama.cpp/ggml/src/ggml-cuda/mmvq.cu ~/joe-link/mmvq.cu.bak-opt-b1 && python3 /tmp/patch_b8x2.py && grep -c b8x2 ~/src/llama.cpp/ggml/src/ggml-cuda/mmvq.cu")
out("PATCH "+o[:2000])
if "PATCH OK" not in o and "PATCH SKIP" not in o:
    out("RSLT integrate FAILED at patch"); raise SystemExit(0)
hb("configure")
rc,o=run("cd ~/src/llama.cpp && cmake -S . -B build-hip-b8x2 -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1010 -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF 2>&1 | tail -15", timeout=600)
out("CMAKE rc=%d %s" % (rc, o[:1800]))
if rc!=0:
    out("RSLT integrate FAILED at cmake"); raise SystemExit(0)
hb("build (long)")
rc,o=run("cd ~/src/llama.cpp && cmake --build build-hip-b8x2 -j8 --target llama-cli llama-bench 2>&1 | tail -25", timeout=6600)
out("BUILD rc=%d %s" % (rc, o[-3500:]))
rc2,o2=run("ls -lh ~/src/llama.cpp/build-hip-b8x2/bin/llama-cli ~/src/llama.cpp/build-hip-b8x2/bin/llama-bench 2>&1")
out("BINS "+o2[:500])
if rc==0:
    d=json.load(open(p)); d["items"][2]["state"]="done"; d["items"][2]["note"]="Kernel wired into mmvq.cu (backup ~/joe-link/mmvq.cu.bak-opt-b1); new build dir build-hip-b8x2 (gfx1010) built clean; stock builds untouched."; d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d,open(p,"w"),indent=1)
    out("FLIP integrate done")
out("[done] opt-llama-integrate")
