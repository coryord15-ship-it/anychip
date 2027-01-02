#!/usr/bin/env python3
import os, subprocess
p = os.path.expanduser('~/fp8-2000-run-out/model_census.jsonl')
if os.path.exists(p):
    lines = sum(1 for _ in open(p))
    print('census lines:', lines, 'bytes:', os.path.getsize(p), flush=True)
    print('last:', open(p).readlines()[-1][:200], flush=True)
else:
    print('no census file', flush=True)
r = subprocess.run(['pgrep', '-af', 'model_census'], capture_output=True, text=True)
print('procs:', r.stdout[:300], flush=True)
print('DONE', flush=True)
