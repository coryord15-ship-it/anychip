import subprocess
def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()
h = "/opt/rocm-7.2.4/include/hip/amd_detail/amd_hip_fp8.h"
print("== defines ==")
print(sh(f"sed -n '40,60p' {h}"))
print("== public free functions around cast_to_f8_from_f32 ==")
print(sh(f"grep -n 'cast_to_f8_from_f32\\|__device__.*fp8\\|fp8.*__device__' {h} | head -15"))
print(sh(f"sed -n '655,700p' {h}"))
print("== fnuz struct ctor qualifiers (959-1010) ==")
print(sh(f"sed -n '955,975p' {h}"))
print("== ocp e4m3 struct ctor qualifiers (2085-2110) ==")
print(sh(f"sed -n '2085,2110p' {h}"))
print("== FP8_HOST_DEVICE define ==")
print(sh(f"grep -n 'define __FP8_HOST__\\|define __FP8_HOST_DEVICE__\\|define __FP8_DEVICE__' {h} | head"))
