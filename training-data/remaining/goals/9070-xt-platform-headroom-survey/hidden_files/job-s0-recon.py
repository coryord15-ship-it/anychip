#!/usr/bin/env python3
"""Survey S0: box asset recon. Read-only inventory. No GPU loads."""
import os, subprocess, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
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
out(run("uname -a; echo ---; free -g; echo ---; lscpu | grep -i -E 'numa|model name' ; echo ---; df -h / /mnt/nvme-stage 2>/dev/null; echo ---; ls /mnt/"))
hb("rocm")
out(run("cat /opt/rocm/.info/version 2>/dev/null; ls /opt/rocm/lib/ | grep -i -E 'hipblas|rocblas' | head; which hipcc rocm-smi; hipcc --version 2>&1 | head -3"))
hb("hip-kernel tree")
out(run(f"find {HOME}/hip-kernel -maxdepth 2 | head -60; echo ---; du -sh {HOME}/hip-kernel/* 2>/dev/null"))
hb("llama.cpp")
out(run(f"ls {HOME}/src/llama.cpp/build*/bin/ 2>/dev/null | head -30; ls -d {HOME}/src/llama.cpp/build* 2>/dev/null; grep -m1 -r 'GGML_HIP' {HOME}/src/llama.cpp/build*/CMakeCache.txt 2>/dev/null | head -3"))
hb("bypass + amd-tools on box")
out(run(f"find {HOME} -maxdepth 3 -iname '*bypass*' 2>/dev/null | head; ls {HOME}/hipblaslt-bypass-gfx1201 2>/dev/null; ls {HOME}/amd-tools 2>/dev/null | head -5"))
hb("venvs / torch")
out(run(f"ls -d {HOME}/*venv* {HOME}/gpu-venv 2>/dev/null; for p in {HOME}/venv-torch-build/bin/python {HOME}/gpu-venv/bin/python /usr/bin/python3; do echo \"== $p\"; $p -c \"import torch; print(torch.__version__, torch.version.hip)\" 2>&1 | head -2; done"))
hb("models")
out(run("ls /mnt/nvme-stage/auth-models/ 2>/dev/null; echo ---; find /mnt -name '*.gguf' -size +5G 2>/dev/null | head; echo ---; ls ~/.lmstudio/models/unsloth/ 2>/dev/null | head"))
hb("joe-link source")
out(run(f"ls -la {HOME}/joe-link/; grep -n 'hip-phases\\|/hip\\|SURVEY\\|phases.json' {HOME}/joe-link/joe-link-linux.py | head -20"))
hb("done")
out("RECON DONE")
