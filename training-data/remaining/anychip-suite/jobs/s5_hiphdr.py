import subprocess
def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()
print(sh("find /opt/rocm* -name 'hip_fp8.h' 2>/dev/null | head -3"))
h = sh("find /opt/rocm* -name 'hip_fp8.h' 2>/dev/null | head -1")
print("HEADER:", h)
print(sh(f"grep -n 'cvt_float_to_fp8\\|__hip_fp8_type\\|__HIP_SAT\\|__HIP_NOSAT\\|saturation' {h} | head -30"))
print(sh(f"grep -n 'struct __hip_fp8\\|__hip_fp8_e4m3\\b' {h} | head -12"))
print(sh(f"sed -n '1,40p' {h}"))
