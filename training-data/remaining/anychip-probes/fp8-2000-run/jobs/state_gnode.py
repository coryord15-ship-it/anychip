#!/usr/bin/env python3
import json, subprocess
r = subprocess.run(['~/fp8-state/statebench', 'gnode', 'e4m3', 'TN', '512', '512', '512'],
                   capture_output=True, text=True, timeout=300)
for line in r.stdout.splitlines():
    line = line.strip()
    if line.startswith('{'):
        print(line, flush=True)
print('rc=', r.returncode, 'err=', r.stderr[-200:], flush=True)
