import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
import json, os
R = json.load(open(os.path.expanduser('~/fp8-2000-run-out/scale_lab3b.json')))
print('148:', json.dumps(R['148']))
