import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
import json
d = json.load(open(os.path.expanduser('~/fp8-2000-run-out/emul_gpu1.json')))
for k in sorted(d):
    v = d[k]
    s = json.dumps(v) if not isinstance(v, str) else v
    print(k, s[:600], flush=True)
print('DONE', flush=True)
