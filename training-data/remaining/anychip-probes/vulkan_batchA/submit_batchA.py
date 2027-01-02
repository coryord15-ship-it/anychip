#!/usr/bin/env python3
"""Submit anychip-vulkan-batchA-9070 to the Windows Joe Link agent and
poll to completion. Verifies idle first; submits exactly once. Saves the
full job output and the parsed RESULTS blob."""
import base64
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_job import build

PROXY = subprocess.run(['bash', '-c', 'echo "${HTTPS_PROXY%:*}:3130"'],
                       capture_output=True, text=True).stdout.strip()
BASE = "http://<tailscale-ip>:8799"
OUT_DIR = os.path.expanduser("~/workspace/anychip-probes")


def curl(args, timeout=25):
    return subprocess.run(['curl', '-s', '-x', PROXY, '--max-time', str(timeout)] + args,
                          capture_output=True, text=True).stdout


def get(path):
    try:
        return json.loads(curl([BASE + path]))
    except Exception:
        return None


st = get('/status')
print('STATUS_BEFORE', json.dumps({k: st.get(k) for k in ('current_job', 'queue', 'version')}) if st else None)
if not st or st.get('current_job'):
    print('AGENT_NOT_IDLE_ABORT')
    sys.exit(1)

code = build()
print(f'JOB_CODE_CHARS {len(code)}')
r = curl(['-X', 'POST', BASE + '/jobs', '-H', 'Content-Type: application/json',
          '-d', json.dumps({'name': 'anychip-vulkan-batchA-9070', 'code': code,
                            'timeout_s': 2400})], timeout=60)
try:
    sub = json.loads(r)
except Exception:
    sub = {}
jid = sub.get('id')
print('SUBMIT', r[:200])
if not jid:
    print('SUBMIT_FAILED')
    sys.exit(1)

final = None
deadline = time.time() + 2700
last_prog = None
while time.time() < deadline:
    final = get(f'/jobs/{jid}')
    wd = get('/watch-data')
    prog = (wd or {}).get('progress') or []
    tag = json.dumps(prog)
    if tag != last_prog:
        print('WATCH_PROGRESS', tag, flush=True)
        last_prog = tag
    if final and final.get('state') in ('done', 'failed', 'killed', 'dead'):
        break
    time.sleep(5)
print('FINAL_STATE', final.get('state') if final else None,
      'EXIT', final.get('exit_code') if final else None)
out = (final or {}).get('output_tail') or ''
with open(os.path.join(OUT_DIR, 'batchA_job_output.txt'), 'w', encoding='utf-8') as fh:
    fh.write(out)
print(f'SAVED_OUTPUT {len(out)} chars')
if 'RESULTS_JSON_B64_BEGIN' in out and 'RESULTS_JSON_B64_END' in out:
    seg = out.split('RESULTS_JSON_B64_BEGIN')[1].split('RESULTS_JSON_B64_END')[0]
    b64 = ''.join(seg.split())
    try:
        results = json.loads(base64.b64decode(b64))
        with open(os.path.join(OUT_DIR, 'results-batchA.json'), 'w', encoding='utf-8') as fh:
            json.dump(results, fh, indent=2)
        print('SAVED_RESULTS_JSON ok')
    except Exception as exc:
        print('RESULTS_PARSE_FAILED', repr(exc))
else:
    print('NO_RESULTS_BLOB_IN_OUTPUT')
print('JOB_OUTPUT_TAIL:')
print(out[-3000:])
