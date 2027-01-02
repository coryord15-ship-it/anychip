#!/usr/bin/env python3
"""Local helper: submit a fetch-style job and decode its CHUNK base64 output.
Usage: local_fetch.py <jobname> <script.py> <wait_s> <outfile>"""
import base64, gzip, re, subprocess, sys

name, script, wait_s, outfile = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
r = subprocess.run(['python3', '~/workspace/joe-link/ls-submit.py', name, script, wait_s],
                   capture_output=True, text=True, timeout=int(wait_s) + 300)
chunks = re.findall(r'CHUNK \d+/\d+ (\S+)', r.stdout)
if not chunks:
    print(r.stdout[-3000:]); print(r.stderr[-1000:]); sys.exit('NO CHUNKS')
raw = gzip.decompress(base64.b64decode(''.join(chunks)))
open(outfile, 'wb').write(raw)
print(f'decoded {len(raw)} bytes -> {outfile}')
