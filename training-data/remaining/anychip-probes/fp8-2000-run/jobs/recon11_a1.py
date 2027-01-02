#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""Fetch common/debug.cpp cb_eval implementation - the sanctioned data-access pattern."""
import subprocess, time
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:7.1f}s] {m}', flush=True)
def sh(cmd, tmo=60):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=tmo).stdout
    except Exception as e:
        return f'ERR {e}'

hb('grep cb_eval in common')
print(sh("grep -rn 'cb_eval\\|tensor_get\\|ggml_backend_buffer_get_base' ~/wave4-llama/src/common/debug.cpp | head -30"), flush=True)
hb('debug.cpp cb function body')
print(sh("awk '/common_debug_cb_eval/,/^}/' ~/wave4-llama/src/common/debug.cpp | head -120"), flush=True)
hb('DONE')
