#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
import time
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:7.1f}s] {m}', flush=True)
OUT = os.path.expanduser('~/fp8-2000-run-out')
txt = open(f'{OUT}/act_qwen4.stats.json').read()
hb('around char 5640:')
print(repr(txt[5450:5850]), flush=True)
hb('first 300:')
print(repr(txt[:300]), flush=True)
hb('DONE')
