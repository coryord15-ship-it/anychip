#!/usr/bin/env python3
import subprocess, shutil
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return r.returncode,(r.stdout+r.stderr).strip()
    except Exception as e: return -9,f"ERR {e}"
P="~/src/rocm-libraries-1010lt/projects/rocsparse/library/src/include/rocsparse_common.hpp"
src=open(P).read()
shutil.copy(P, P+".bak-opt-hollow")
subs=[
("""        return rocsparse_float_complex(__scoped_atomic_load_n((const float*)ptr, order, scope),
                                       __scoped_atomic_load_n((const float*)ptr + 1, order, scope));""",
 """        return rocsparse_float_complex(
            __int_as_float(__scoped_atomic_load_n((const unsigned int*)ptr, order, scope)),
            __int_as_float(
                __scoped_atomic_load_n((const unsigned int*)ptr + 1, order, scope)));"""),
("""        return rocsparse_double_complex(
            __scoped_atomic_load_n((const double*)ptr, order, scope),
            __scoped_atomic_load_n((const double*)ptr + 1, order, scope));""",
 """        return rocsparse_double_complex(
            __longlong_as_double(
                __scoped_atomic_load_n((const unsigned long long*)ptr, order, scope)),
            __longlong_as_double(
                __scoped_atomic_load_n((const unsigned long long*)ptr + 1, order, scope)));"""),
("""        __scoped_atomic_store_n((float*)ptr, std::real(val), order, scope);
        __scoped_atomic_store_n((float*)ptr + 1, std::imag(val), order, scope);""",
 """        __scoped_atomic_store_n((unsigned int*)ptr, __float_as_int(std::real(val)), order, scope);
        __scoped_atomic_store_n(
            (unsigned int*)ptr + 1, __float_as_int(std::imag(val)), order, scope);"""),
("""        __scoped_atomic_store_n((double*)ptr, std::real(val), order, scope);
        __scoped_atomic_store_n((double*)ptr + 1, std::imag(val), order, scope);""",
 """        __scoped_atomic_store_n(
            (unsigned long long*)ptr, __double_as_longlong(std::real(val)), order, scope);
        __scoped_atomic_store_n(
            (unsigned long long*)ptr + 1, __double_as_longlong(std::imag(val)), order, scope);"""),
]
for a,b in subs:
    assert src.count(a)==1, f"ANCHOR COUNT {src.count(a)} for {a[:60]}"
    src=src.replace(a,b)
open(P,"w").write(src)
print("PATCH OK, 4 substitutions")
rc,o=run("git -C ~/src/rocm-libraries-1010lt diff --stat; git -C ~/src/rocm-libraries-1010lt diff projects/rocsparse | head -80")
print(o[:4000])
print("[done] sparse-patch")
