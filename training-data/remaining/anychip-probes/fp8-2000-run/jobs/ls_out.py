import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
import os
for f in sorted(os.listdir(os.path.expanduser('~/fp8-2000-run-out'))):
    if f.startswith('act2') or f.startswith('act_'):
        print(f, os.path.getsize(os.path.expanduser(f'~/fp8-2000-run-out/{f}')), flush=True)
