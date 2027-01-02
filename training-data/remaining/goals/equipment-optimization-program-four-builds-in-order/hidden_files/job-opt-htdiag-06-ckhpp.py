#!/usr/bin/env python3
import os, subprocess
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def run(cmd, timeout=300):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash")
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -9, f"ERR {ex}"
print("[hb] ck.hpp lines 60-100 verbatim", flush=True)
rc,o=run("sed -n '60,100p' /opt/rocm/include/ck/ck.hpp | cat -n | sed 's/^/CKHPP /'")
out(o[-3200:])
print("[hb] common_header.hpp lines 1-40", flush=True)
rc,o=run("sed -n '1,40p' /opt/rocm/include/ck/utility/common_header.hpp | grep -n 'include\\|pragma' | head -42")
out(o[-1800:])
print("[hb] does anything in the chain include ck.hpp before common_header in the failing TU?", flush=True)
rc,o=run("head -40 ~/src/rocm-libraries/projects/hiptensor/library/src/contraction/device/device_contraction_bilinear_m6_n6_k6_xdl_c_shuffle_bf16_bf16_bf16_bf16_kknn_instance.cpp | grep -n 'include' | head -20; echo ===; grep -rn 'CK_BUFFER_RESOURCE_3RD_DWORD' /opt/rocm/include/ck/*.hpp | head; echo ===; grep -rln 'define CK_BUFFER_RESOURCE_3RD_DWORD' /opt/rocm/include/")
out(o[-1800:])
print("[done] htdiag-ckhpp", flush=True)
