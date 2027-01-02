#!/usr/bin/env python3
import json, os
p = os.path.expanduser('~/fp8-2000-run-out/err_gpu_model2.json')
R = json.load(open(p))
print('keys:', list(R.keys()))
for k in ('789', '807'):
    if k in R: print(f'== {k} =='); print(str(R[k])[:600]); print()
