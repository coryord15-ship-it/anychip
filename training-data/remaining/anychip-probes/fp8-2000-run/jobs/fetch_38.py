import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
import json
R = json.load(open(os.path.expanduser('~/fp8-2000-run-out/calib_pc1.json')))
print('1038', json.dumps(R.get('1038'), default=float), flush=True)
print('1055cache', json.dumps(R['1055']['type_curves'].get('cache'), default=float), flush=True)
print('1040attn', json.dumps(R['1040']['by_type'].get('attn'), default=float), 'ffn', json.dumps(R['1040']['by_type'].get('ffn'), default=float), flush=True)
