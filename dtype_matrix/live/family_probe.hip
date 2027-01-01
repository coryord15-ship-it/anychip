// Phase 13 dtype-matrix live probe skeleton.
// Owner compile:
//   hipcc --offload-arch=gfx1201 dtype_matrix/live/family_probe.hip -o /tmp/dtype_probe
//   hipcc --offload-arch=gfx1010 dtype_matrix/live/family_probe.hip -o /tmp/dtype_probe_1010
// This file records no measurements by itself. Live numbers stay
// UNVERIFIED until the owner runs the binary on the named GPU.

#include <hip/hip_runtime.h>
#include <stdio.h>
#include <string.h>

__global__ void touch(float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (float)i;
}

int main(int argc, char** argv) {
    const char* family = "packed_simd_math";
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--family") && i + 1 < argc) family = argv[++i];
    }
    printf("family=%s\n", family);
    printf("status=UNVERIFIED\n");
    printf("note=skeleton only; owner records live metrics separately\n");
    return 0;
}
