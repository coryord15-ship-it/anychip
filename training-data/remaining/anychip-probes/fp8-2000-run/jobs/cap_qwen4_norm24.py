#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 5: fp8cap full-save of Qwen4 layer-24 ffn_norm (the router
input) for SCALE #202/#203. Reuses the fp8cap binary + prompt built by
a1_capture.py in session 3; fullsave target name verified against the
session-3 capture base census (ffn_norm exists for Qwen4; layer 24 is a full
MoE layer per recon18: blk.24.ffn_gate_inp.weight (2048, 256) F32)."""
import subprocess, time, os
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)

WORK = os.path.expanduser('~/fp8cap')
OUT = os.path.expanduser('~/fp8-2000-run-out')
assert os.path.exists(f'{WORK}/fp8cap'), 'fp8cap binary missing'
assert os.path.exists(f'{WORK}/prompt.txt'), 'prompt missing'
hb('fp8cap + prompt present')

def stream(cmd, tmo=2400, env=None):
    e = dict(os.environ); e.update(env or {})
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, env=e, bufsize=1)
    start = time.time()
    for line in p.stdout:
        print(line, end='', flush=True)
        if time.time() - start > tmo:
            p.kill(); print('STREAM TIMEOUT KILLED', flush=True); break
    p.wait()
    return p.returncode

ENV = {'ROCR_VISIBLE_DEVICES': '0', 'TENSILE_AUTO_GSU_ALGO': '1'}
QWEN = '/mnt/nvme-stage/models/llm/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
hb('Qwen4 l24 capture start (ngl=18, fullsave ffn_norm-24)')
rc = stream(f'cd {WORK} && ./fp8cap "{QWEN}" 18 {OUT}/actq_l24 {WORK}/prompt.txt "hc_combine-24,ffn_moe_logits-24,norm-24" 1', tmo=2400, env=ENV)
print('capture rc:', rc, flush=True)
p = subprocess.run(f'ls -la {OUT}/actq_l24* 2>/dev/null', shell=True, capture_output=True, text=True)
print(p.stdout, flush=True)
hb('DONE')
