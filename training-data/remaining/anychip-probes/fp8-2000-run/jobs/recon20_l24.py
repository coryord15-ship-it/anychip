#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 5 recon20: list EVERY graph tensor name ending in -24 from
the norm24 capture stats (regex over raw text), with ne, to identify the true
input tensor of the layer-24 MoE gate GEMM and the real router logits tensor."""
import re
txt = open(os.path.expanduser('~/fp8-2000-run-out/actq_norm24.stats.json')).read()
pairs = re.findall(r'"([^"]+)":\s*\{"type":"([^"]+)", "ne":\[([^\]]+)\]', txt)
for nm, ty, ne in pairs:
    if nm.endswith('-24'):
        print(f'{nm}  type={ty} ne={ne}', flush=True)
print('RECON20 DONE', flush=True)
