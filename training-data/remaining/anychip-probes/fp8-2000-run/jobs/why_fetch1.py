#!/usr/bin/env python3
import json, os
p = os.path.expanduser('~/fp8-2000-run-out/why_w23_results.json')
d = json.load(open(p))
print('dirs:', json.dumps(d.get('dirs')), flush=True)
print('headers:', json.dumps(d.get('headers')), flush=True)
print('fp8_4096:', json.dumps(d['sweep'].get('fp8_e4m3fn_4096x4096')), flush=True)
print('copy_into:', json.dumps(d.get('copy_into')), flush=True)
print('DONE', flush=True)
