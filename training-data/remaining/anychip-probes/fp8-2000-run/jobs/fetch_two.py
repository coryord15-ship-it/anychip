#!/usr/bin/env python3
import json, os
for nm in ('serve_llama', 'serve_torch2'):
    d = json.load(open(os.path.expanduser(f'~/fp8-2000-run-out/{nm}.json')))
    s = json.dumps(d)
    print(nm, s[:3600], flush=True)
print('DONE', flush=True)
