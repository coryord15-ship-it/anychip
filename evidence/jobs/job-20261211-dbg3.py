import subprocess, os
def run(cmd, timeout=600):
    p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout + p.stderr)
rc, out = run("/opt/rocm-7.2.4/bin/hipcc -O2 --offload-arch=gfx1201 -o /tmp/smoke_dbg /tmp/smoke_dbg.cpp -I/opt/rocm-7.2.4/include -L/opt/rocm-7.2.4/lib -lrocblas -lhipblaslt -lamdhip64 > /tmp/build1.log 2>&1; echo RC=$?; grep -c 'error:' /tmp/build1.log; grep 'error:' /tmp/build1.log | head -6; ls -la /tmp/smoke_dbg 2>/dev/null || echo NO_BINARY")
print("TIER1:", out[-1400:], flush=True)
rc, out = run("/opt/rocm-7.2.4/bin/hipcc -O2 --offload-arch=gfx1201 -o /tmp/smoke2_dbg /tmp/smoke2_dbg.cpp -I/opt/rocm-7.2.4/include -L/opt/rocm-7.2.4/lib -lrocsparse -lMIOpen -lrccl -lamdhip64 > /tmp/build2.log 2>&1; echo RC=$?; grep -c 'error:' /tmp/build2.log; grep 'error:' /tmp/build2.log | head -6; ls -la /tmp/smoke2_dbg 2>/dev/null || echo NO_BINARY")
print("TIER2:", out[-1400:], flush=True)
print("DONE_DBG3", flush=True)
