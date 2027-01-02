#!/usr/bin/env python3
P="~/src/rocm-libraries-1010lt/projects/rocsparse/library/src/include/rocsparse_common.hpp"
src=open(P).read()
anchor="""    template <typename T>
    __device__ __forceinline__ T atomic_load(const T* ptr, int order, int scope)
    {
        return __scoped_atomic_load_n(ptr, order, scope);
    }
"""
add="""    template <>
    __device__ __forceinline__ float atomic_load(const float* ptr, int order, int scope)
    {
        return __int_as_float(
            __scoped_atomic_load_n((const unsigned int*)ptr, order, scope));
    }

    template <>
    __device__ __forceinline__ double atomic_load(const double* ptr, int order, int scope)
    {
        return __longlong_as_double(
            __scoped_atomic_load_n((const unsigned long long*)ptr, order, scope));
    }
"""
assert src.count(anchor)==1
src=src.replace(anchor, anchor+add)
anchor2="""    template <typename T>
    __device__ __forceinline__ void atomic_store(T* ptr, T val, int order, int scope)
    {
        __scoped_atomic_store_n(ptr, val, order, scope);
    }
"""
add2="""    template <>
    __device__ __forceinline__ void atomic_store(float* ptr, float val, int order, int scope)
    {
        __scoped_atomic_store_n((unsigned int*)ptr, __float_as_int(val), order, scope);
    }

    template <>
    __device__ __forceinline__ void atomic_store(double* ptr, double val, int order, int scope)
    {
        __scoped_atomic_store_n(
            (unsigned long long*)ptr, __double_as_longlong(val), order, scope);
    }
"""
assert src.count(anchor2)==1
src=src.replace(anchor2, anchor2+add2)
open(P,"w").write(src)
print("PATCH2 OK")
print("[done] sparse-patch2")
