#!/usr/bin/env python3
import json, os
d = json.load(open(os.path.expanduser('~/fp8-2000-run-out/lane_codegen.json')))
print(json.dumps(d)[:3000], flush=True)
print('DONE', flush=True)
