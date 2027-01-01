/* Minimal HIP stub so CI can syntax-check the INT4 wrapper without ROCm. */
#pragma once
#include <stddef.h>

typedef int hipError_t;
static const hipError_t hipSuccess = 0;

enum hipMemcpyKind { hipMemcpyHostToDevice = 1, hipMemcpyDeviceToHost = 2 };

struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1)
        : x(x_), y(y_), z(z_) {}
};

struct __anychip_uint3 { unsigned x, y, z; };
static __anychip_uint3 threadIdx = {0, 0, 0};

#ifndef __global__
#define __global__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __host__
#define __host__
#endif

template <typename T>
static inline hipError_t hipMalloc(T** ptr, size_t) {
    *ptr = nullptr;
    return hipSuccess;
}
static inline hipError_t hipFree(void*) { return hipSuccess; }
static inline hipError_t hipMemcpy(void*, const void*, size_t, hipMemcpyKind) {
    return hipSuccess;
}
static inline hipError_t hipDeviceSynchronize() { return hipSuccess; }

#define hipLaunchKernelGGL(kernel, grid, block, shared, stream, ...) \
    do { (void)(grid); (void)(block); (void)(shared); (void)(stream); } while (0)

/* Host syntax-check stand-in. Real gfx1201 clang provides the builtin. */
typedef int __anychip_v2int __attribute__((ext_vector_type(2)));
typedef int __anychip_v8int __attribute__((ext_vector_type(8)));
static inline __anychip_v8int __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(
    bool, __anychip_v2int, bool, __anychip_v2int, __anychip_v8int, bool) {
    __anychip_v8int z = {0, 0, 0, 0, 0, 0, 0, 0};
    return z;
}
