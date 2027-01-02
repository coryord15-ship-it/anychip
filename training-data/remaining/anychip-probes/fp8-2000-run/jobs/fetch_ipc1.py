import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
import json
R = json.load(open(os.path.expanduser('~/fp8-2000-run-out/input_pc1.json')))
for k in ('881', '882', '940', '941', '943'):
    print(k, json.dumps(R[k], default=float)[:1800], flush=True)
