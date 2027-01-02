#!/usr/bin/env python3
import json, os
for name in ('env_long', 'env_llama'):
    p = os.path.expanduser(f'~/fp8-2000-run-out/{name}.json')
    print(f'##### {name} #####')
    if not os.path.exists(p): print('MISSING'); continue
    R = json.load(open(p))
    for k, v in R.items():
        print(f'== {k} =='); print(str(v)[:1200]); print()
