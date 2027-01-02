#!/usr/bin/env python3
import json, os
d = json.load(open(os.path.expanduser('~/fp8-2000-run-out/serve_torch2.json')))
print(json.dumps(d)[:7200], flush=True)
print('DONE', flush=True)
