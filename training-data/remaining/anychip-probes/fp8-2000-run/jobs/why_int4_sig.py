#!/usr/bin/env python3
import subprocess
def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
    return r.stdout + r.stderr
print(sh("sed -n '970,1000p' /opt/rocm/include/rocwmma/internal/wmma_impl.hpp"), flush=True)
print(sh("grep -n 'iu4\\|16x16x32' /opt/rocm/include/rocwmma/internal/wmma_impl.hpp | head -20"), flush=True)
print('DONE', flush=True)
