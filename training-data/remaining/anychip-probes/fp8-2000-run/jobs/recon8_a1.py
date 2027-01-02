#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""Session 3 recon part 2: wave4-llama tree + eval-callback API + glimmer arch support."""
import subprocess, time
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:7.1f}s] {m}', flush=True)
def sh(cmd, tmo=60):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=tmo).stdout.strip()
    except Exception as e:
        return f'ERR {e}'

hb('wave4-llama top')
print(sh('ls ~/wave4-llama | tr "\n" " "'), flush=True)
hb('build/bin')
print(sh('ls ~/wave4-llama/build/bin 2>/dev/null | tr "\n" " "'), flush=True)
hb('libs')
print(sh('find ~/wave4-llama/build -maxdepth 2 -name "libllama*" -o -maxdepth 2 -name "libggml*" 2>/dev/null | tr "\n" " "'), flush=True)
hb('llama.h cb_eval')
print(sh("grep -n 'cb_eval' ~/wave4-llama/include/llama.h | head -8"), flush=True)
hb('ggml backend sched eval cb')
print(sh("grep -rn 'sched_set_eval_callback\\|ggml_sched_eval_callback' ~/wave4-llama/ggml/include/*.h | head -8"), flush=True)
hb('glimmer/muse arch in tree?')
print(sh("grep -rln 'muse_glimmer\\|MUSE_GLIMMER\\|glimmer' ~/wave4-llama/src/ ~/wave4-llama/ggml/src/ 2>/dev/null | head; grep -rn 'LLM_ARCH' ~/wave4-llama/src/llama-arch.h 2>/dev/null | grep -i 'glimmer\\|muse' | head"), flush=True)
hb('arch list sample')
print(sh("grep -n 'LLM_ARCH_' ~/wave4-llama/src/llama-arch.h | tail -15"), flush=True)
hb('commit')
print(sh('cd ~/wave4-llama && git log --oneline -2 2>/dev/null'), flush=True)
hb('cmake cache backend')
print(sh("grep -E 'GGML_HIP:|GGML_VULKAN:|CMAKE_BUILD_TYPE' ~/wave4-llama/build/CMakeCache.txt 2>/dev/null"), flush=True)
hb('gguf arch strings')
for p in ['/mnt/nvme-stage/our-exl3/doors/glimmer/glimmer-baseline-q4km.gguf',
          '/mnt/nvme-stage/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/Particle-Muse-Glimmer-1.5-30B-Q3_K_M.gguf',
          '/mnt/nvme-stage/models/work/auth-phase2/qwen4-f16.gguf']:
    try:
        d = open(p, 'rb').read(300000)
        i = d.find(b'general.architecture')
        print(p.split('/')[-1], '->', d[i:i+90] if i >= 0 else 'NOT FOUND', flush=True)
    except Exception as e:
        print(p, 'ERR', e, flush=True)
hb('DONE')
