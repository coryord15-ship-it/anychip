#!/usr/bin/env python3
"""Survey S0b: recon part 2 (head sections cut off last time). Read-only."""
import os, subprocess, time
os.nice(10)
HOME = "~"
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=120):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return "TIMEOUT"

hb("sysinfo")
out(run("free -g | head -2; lscpu | grep -i -E 'numa|model name|socket|core'; echo ---; cat /sys/class/drm/card*/device/pp_dpm_sclk 2>/dev/null | head -5; rocm-smi --showproductname 2>/dev/null | head -8"))
hb("rocmver")
out(run("cat /opt/rocm/.info/version 2>/dev/null; ls /opt/rocm/lib/libhipblaslt* /opt/rocm/lib/librocblas* 2>/dev/null; apt list --installed 2>/dev/null | grep -i -E 'rocm|hipblas' | head -5"))
hb("hip-kernel tree")
out(run(f"find {HOME}/hip-kernel -maxdepth 2 | head -50; echo ---; du -sh {HOME}/hip-kernel/* 2>/dev/null; ls -la {HOME}/hip-kernel/b3/ 2>/dev/null | head -20"))
hb("llama builds")
out(run(f"ls -d {HOME}/src/llama.cpp/build* ; for d in {HOME}/src/llama.cpp/build*; do echo \"== $d\"; ls $d/bin 2>/dev/null | grep -E 'bench|cli|server|quantize' | head -6; grep -m1 'CMAKE_HIP_ARCHITECTURES\\|GGML_HIP' $d/CMakeCache.txt 2>/dev/null; done"))
hb("torch1201 venv")
out(run(f"{HOME}/torch1201-venv/bin/python -c \"import torch; print('torch', torch.__version__, 'hip', torch.version.hip); print('dev', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')\" 2>&1 | head -5; {HOME}/torch1201-venv/bin/pip list 2>/dev/null | grep -i -E 'torch|numpy' "))
hb("done")
out("RECON2 DONE")
