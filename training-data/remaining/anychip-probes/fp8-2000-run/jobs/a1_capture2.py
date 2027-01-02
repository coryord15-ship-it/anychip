#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""A1 capture run 2: Glimmer from the door-baseline Q4_K_M GGUF (same file the #94
weights come from), with full-tensor saves of attn_norm-24 and ffn_norm-24.
Reuses the fp8cap binary + prompt built by a1_capture.py."""
import subprocess, time, os
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)

def stream(cmd, tmo=3000, env=None):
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

WORK = os.path.expanduser('~/fp8cap')
OUT = os.path.expanduser('~/fp8-2000-run-out')
assert os.path.exists(f'{WORK}/fp8cap'), 'fp8cap binary missing'
ENV = {'ROCR_VISIBLE_DEVICES': '0', 'TENSILE_AUTO_GSU_ALGO': '1'}
GLIM = '/mnt/nvme-stage/our-exl3/doors/glimmer/glimmer-baseline-q4km.gguf'
hb('Glimmer baseline Q4_K_M capture start (ngl=30, full saves on)')
rc = stream(f'cd {WORK} && ./fp8cap "{GLIM}" 30 {OUT}/act_glimmer_base {WORK}/prompt.txt "attn_norm-24,ffn_norm-24" 24', tmo=3000, env=ENV)
print('rc:', rc, flush=True)
p = subprocess.run(f'ls -la {OUT}/act_glimmer_base*', shell=True, capture_output=True, text=True)
print(p.stdout, flush=True)
hb('DONE')
