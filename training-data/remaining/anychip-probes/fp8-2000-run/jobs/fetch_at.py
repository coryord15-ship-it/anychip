import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
import json
R = json.load(open(os.path.expanduser('~/fp8-2000-run-out/attn_pc1.json')))
for k in ('1292', '1306', '1329', '1334', '1354', '1295'):
    v = R.get(k)
    print(k, json.dumps(v, default=float)[:600] if v else v, flush=True)
