// DRAFT - NOT POSTED
// Minimal INT4 WMMA wrapper for gfx1201 (RDNA4, wave32).
// Builtin: __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12
// LLVM signature: V8iIbV2iIbV2iV8iIb
//   v8int builtin(bool a_neg, v2int A, bool b_neg, v2int B, v8int C, bool clamp)
// a_neg / b_neg / clamp must be compile-time constants.
//
// Constant-fill is layout-free: every A nibble = a, every B nibble = b,
// so every C element equals K*a*b + C0 with K=32. That is the same
// correctness gate recorded in campaigns/fp8-2000/WHY-PHASE-LOG.md.
// Accumulator store uses the documented gfx12 lane-group-split layout:
//   i = (lane / 16) * 8 + g ;  j = lane % 16
//
// Live compile and run on an RX 9070 XT is the owner/Joe step.
// CI has no GPU; this file is a HIP translation unit, not a measured kernel.
//
// Compile (owner box, ROCm 7.2.4):
//   hipcc --offload-arch=gfx1201 -O2 -std=c++17 \
//       kernel/int4_wmma_gfx1201.hip -o int4_wmma_gfx1201

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

using v2int = int __attribute__((ext_vector_type(2)));
using v8int = int __attribute__((ext_vector_type(8)));

static constexpr int TILE_M = 16;
static constexpr int TILE_N = 16;
static constexpr int TILE_K = 32;
static constexpr int WAVE = 32;

__device__ inline int pack8_nibbles(int nibble) {
    int v = nibble & 0xF;
    int out = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        out |= v << (4 * i);
    }
    return out;
}

template <bool SignA, bool SignB, bool Clamp>
__global__ void wmma_iu4_constant_fill(int a_nibble, int b_nibble, int c0,
                                       int* out_c) {
    const int lane = static_cast<int>(threadIdx.x);
    const int packed_a = pack8_nibbles(a_nibble);
    const int packed_b = pack8_nibbles(b_nibble);
    v2int frag_a;
    frag_a[0] = packed_a;
    frag_a[1] = packed_a;
    v2int frag_b;
    frag_b[0] = packed_b;
    frag_b[1] = packed_b;
    v8int frag_c;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        frag_c[g] = c0;
    }
    frag_c = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(
        SignA, frag_a, SignB, frag_b, frag_c, Clamp);
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        const int i = (lane / 16) * 8 + g;
        const int j = lane % 16;
        out_c[i * TILE_N + j] = frag_c[g];
    }
}

static int decode_iu4(int nibble, bool signed_op) {
    int n = nibble & 0xF;
    if (signed_op && n >= 8) {
        return n - 16;
    }
    return n;
}

static int expected_constant(int a, int b, int c0, bool sign_a, bool sign_b) {
    return TILE_K * decode_iu4(a, sign_a) * decode_iu4(b, sign_b) + c0;
}

template <bool SignA, bool SignB>
static int run_case(int a, int b, int c0, const char* label) {
    int* d_out = nullptr;
    hipError_t st = hipMalloc(&d_out, TILE_M * TILE_N * sizeof(int));
    if (st != hipSuccess) {
        std::printf("FAIL %s hipMalloc\n", label);
        return 1;
    }
    hipLaunchKernelGGL((wmma_iu4_constant_fill<SignA, SignB, false>),
                       dim3(1), dim3(WAVE), 0, 0, a, b, c0, d_out);
    st = hipDeviceSynchronize();
    if (st != hipSuccess) {
        std::printf("FAIL %s sync\n", label);
        hipFree(d_out);
        return 1;
    }
    int h_out[TILE_M * TILE_N];
    st = hipMemcpy(h_out, d_out, sizeof(h_out), hipMemcpyDeviceToHost);
    hipFree(d_out);
    if (st != hipSuccess) {
        std::printf("FAIL %s memcpy\n", label);
        return 1;
    }
    const int want = expected_constant(a, b, c0, SignA, SignB);
    int mn = h_out[0];
    int mx = h_out[0];
    int mismatches = 0;
    for (int i = 0; i < TILE_M * TILE_N; ++i) {
        if (h_out[i] < mn) mn = h_out[i];
        if (h_out[i] > mx) mx = h_out[i];
        if (h_out[i] != want) mismatches += 1;
    }
    if (mismatches || mn != want || mx != want) {
        std::printf("FAIL %s mismatches=%d min=%d max=%d want=%d\n",
                    label, mismatches, mn, mx, want);
        return 1;
    }
    std::printf("PASS %s value=%d (min==max)\n", label, want);
    return 0;
}

int main() {
    int fails = 0;
    fails += run_case<false, false>(1, 1, 0, "(1,1,0) unsigned");
    fails += run_case<false, false>(3, 2, 0, "(3,2,0) unsigned");
    fails += run_case<false, false>(15, 15, 0, "(15,15,0) unsigned");
    fails += run_case<false, false>(0, 5, 0, "(0,5,0) unsigned");
    fails += run_case<false, false>(2, 3, 7, "(2,3,C0=7) unsigned");
    fails += run_case<true, true>(0xF, 0xF, 0, "signed 0xF x 0xF");
    fails += run_case<true, false>(0xF, 15, 0, "signA=1 signB=0");
    if (fails) {
        std::printf("INT4 WMMA wrapper: %d case(s) failed\n", fails);
        return 1;
    }
    std::printf("INT4 WMMA wrapper: all constant-fill cases exact\n");
    std::printf("Throughput of this wrapper: not yet measured\n");
    return 0;
}
