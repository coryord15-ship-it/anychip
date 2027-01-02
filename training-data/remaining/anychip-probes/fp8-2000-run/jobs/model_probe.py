#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""Probe the session-7 err_gpu_model2.json structure for MODEL-family reuse."""
import json, os
p = os.path.expanduser('~/fp8-2000-run-out/err_gpu_model2.json')
R = json.load(open(p))
print('top keys:', list(R.keys())[:20], flush=True)
for k in list(R.keys())[:20]:
    v = R[k]
    print(k, type(v).__name__, str(v)[:220], flush=True)
# also list other candidate data files
d = os.path.expanduser('~/fp8-2000-run-out')
print('files:', sorted(os.listdir(d))[:60], flush=True)
print('DONE', flush=True)
