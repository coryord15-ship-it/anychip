#!/usr/bin/env python3
import json, os
d = json.load(open(os.path.expanduser('~/fp8-2000-run-out/serve_torch1.json')))
print(json.dumps(d)[:7000], flush=True)
print('DONE', flush=True)
