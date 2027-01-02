#!/usr/bin/env python3
import json, os
p = os.path.expanduser('~/fp8-2000-run-out/cap9_results.json')
d = json.load(open(p))
print(json.dumps(d)[:7500], flush=True)
print('DONE', flush=True)
