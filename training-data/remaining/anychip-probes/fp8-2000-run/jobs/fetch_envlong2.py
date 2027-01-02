#!/usr/bin/env python3
import json, os
R = json.load(open(os.path.expanduser('~/fp8-2000-run-out/env_long.json')))
print('keys:', list(R.keys()))
for k in ('trend672', 'dvfs673'):
    if k in R: print(f'== {k} =='); print(str(R[k])[:1500]); print()
