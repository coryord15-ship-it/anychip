#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""Fetch the in-tree eval-callback example source (two chunks) + its CMake."""
import subprocess, time
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:7.1f}s] {m}', flush=True)
def sh(cmd, tmo=60):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=tmo).stdout
    except Exception as e:
        return f'ERR {e}'

E = '~/wave4-llama/src/examples/eval-callback'
hb('files')
print(sh(f'ls {E}'), flush=True)
hb('cpp lines 1-110')
print(sh(f'sed -n "1,110p" {E}/eval-callback.cpp'), flush=True)
hb('DONE1')
