import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
import json
OUT = os.path.expanduser('~/fp8-2000-run-out')
R = json.load(open(f'{OUT}/sparse_pc1.json'))
for k in ('980', '989', '990', '979'):
    print(k, json.dumps(R.get(k), default=float)[:900], flush=True)
