import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
import json
R = json.load(open(os.path.expanduser('~/fp8-2000-run-out/mixed_gpu1.json')))
print('1187', json.dumps(R['1187']['by_size'], default=float), flush=True)
print('1109', json.dumps(R['1109'], default=float), flush=True)
