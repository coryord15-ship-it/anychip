import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
import json
R = json.load(open(os.path.expanduser('~/fp8-2000-run-out/determ_gpu1.json')))
print('cells:', len(R), flush=True)
for k in ('1848', '1850', '1855', '1856', '1857', '1858', '1859', '1863', '1864', '1866', '1867', '1868', '1834', '1841', '1842', '1843'):
    print(k, json.dumps(R.get(k), default=float)[:220], flush=True)
