#!/usr/bin/env python3
import json, os
p = os.path.expanduser('~/fp8-2000-run-out/env_cold.json')
if os.path.exists(p):
    R = json.load(open(p))
    for k, v in R.items():
        print(f'== {k} =='); print(str(v)[:700]); print()
else:
    print('env_cold.json MISSING')
