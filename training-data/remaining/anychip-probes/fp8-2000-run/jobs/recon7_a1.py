#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""Session 3 recon: wave4-llama tree state, eval-callback API surface, model inventory."""
import subprocess, time
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:7.1f}s] {m}', flush=True)
def sh(cmd, tmo=60):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=tmo).stdout.strip()
    except Exception as e:
        return f'ERR {e}'

hb('wave4-llama top level')
print(sh('ls ~/wave4-llama'), flush=True)
hb('build dir')
print(sh('ls ~/wave4-llama/build 2>/dev/null | head -30; echo ---; ls ~/wave4-llama/build/bin 2>/dev/null | head -40'), flush=True)
hb('shared libs')
print(sh('find ~/wave4-llama/build -maxdepth 3 -name "*.so*" 2>/dev/null | head -20'), flush=True)
hb('llama.h eval callback')
print(sh("grep -n 'cb_eval\\|eval_callback' ~/wave4-llama/include/llama.h | head -20"), flush=True)
hb('ggml-backend.h eval callback')
print(sh("grep -rn 'eval_callback' ~/wave4-llama/ggml/include/ggml-backend.h | head -10"), flush=True)
hb('ggml version / commit')
print(sh('cd ~/wave4-llama && git log --oneline -3 2>/dev/null; git status --porcelain 2>/dev/null | head -5'), flush=True)
hb('cmake / compiler')
print(sh('which cmake g++ gcc; cmake --version 2>/dev/null | head -1; g++ --version | head -1; nproc; free -g | head -2'), flush=True)
hb('disk')
print(sh('df -h ~ /mnt/nvme-stage 2>/dev/null'), flush=True)
hb('models on nvme-stage')
print(sh('ls /mnt/nvme-stage/models/ 2>/dev/null; echo ---; ls /mnt/nvme-stage/models/work/auth-phase2/ 2>/dev/null | head; echo ---; du -sh /mnt/nvme-stage/models/glimmer-1.5-hf 2>/dev/null'), flush=True)
hb('GGUF files anywhere likely')
print(sh("find /mnt/nvme-stage ~/ -maxdepth 5 -name '*.gguf' 2>/dev/null | head -20"), flush=True)
hb('glimmer config')
print(sh('cat /mnt/nvme-stage/models/glimmer-1.5-hf/config.json 2>/dev/null | head -60'), flush=True)
hb('DONE')
