#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""Session 3 recon part 3: exact eval-callback API at the correct tree root (~/wave4-llama/src)."""
import subprocess, time
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:7.1f}s] {m}', flush=True)
def sh(cmd, tmo=60):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=tmo).stdout.strip()
    except Exception as e:
        return f'ERR {e}'

R = '~/wave4-llama/src'
hb('repo root listing')
print(sh(f'ls {R} | tr "\n" " "'), flush=True)
hb('examples dir?')
print(sh(f'ls {R}/examples 2>/dev/null | tr "\n" " " | head -c 400'), flush=True)
hb('llama.h cb_eval')
print(sh(f"grep -n 'cb_eval' {R}/include/llama.h"), flush=True)
hb('ggml-backend eval callback typedef')
print(sh(f"grep -n 'eval_callback' {R}/ggml/include/ggml-backend.h | head"), flush=True)
hb('context params fields')
print(sh(f"grep -n 'flash_attn\\|n_ctx\\|n_batch\\|n_ubatch' {R}/include/llama.h | head -20"), flush=True)
hb('model params n_gpu_layers')
print(sh(f"grep -n 'n_gpu_layers\\|main_gpu\\|split_mode' {R}/include/llama.h | head"), flush=True)
hb('tokenize api')
print(sh(f"grep -n 'llama_tokenize\\|llama_vocab_get_text\\|llama_model_get_vocab' {R}/include/llama.h | head"), flush=True)
hb('tensor get api')
print(sh(f"grep -n 'ggml_backend_tensor_get' {R}/ggml/include/ggml-backend.h | head -5"), flush=True)
hb('muse-glimmer model file size / tensor names in graph builder')
print(sh(f"grep -n 'ggml_format_name\\|cb(' {R}/src/models/muse-glimmer.cpp | head -30"), flush=True)
hb('qwen4exp tensor names')
print(sh(f"ls {R}/src/models/ | tr '\n' ' ' | head -c 600"), flush=True)
hb('DONE')
