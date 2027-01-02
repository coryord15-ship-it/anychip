import subprocess
def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()
h = "/opt/rocm-7.2.4/include/hip/amd_detail/amd_hip_fp8.h"
print(sh(f"grep -n 'cvt_float_to_fp8\\|cvt_fp8_to_float' {h} | head -20"))
print(sh(f"grep -n 'enum.*__hip_fp8_type\\|__HIP_E4M3\\|__HIP_E5M2\\|FNUZ' {h} | head -20"))
print(sh(f"grep -n 'SAT\\|ROUND' {h} | head -20"))
print(sh(f"grep -n 'struct __hip_fp8' {h} | head -10"))
