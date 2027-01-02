#!/usr/bin/env python3
"""List model files under D:\\models\\llm (depth-limited) via one Joe Link job."""
import json
import subprocess
import sys
import time

PROXY = subprocess.run(['bash', '-c', 'echo "${HTTPS_PROXY%:*}:3130"'],
                       capture_output=True, text=True).stdout.strip()
BASE = "http://<tailscale-ip>:8799"

CODE = r'''
import json, os
root = r"D:\models\llm"
out = []
for dirpath, dirnames, filenames in os.walk(root):
    depth = dirpath[len(root):].count(os.sep)
    if depth > 3:
        dirnames[:] = []
        continue
    for fn in filenames:
        fp = os.path.join(dirpath, fn)
        try:
            out.append([fp, os.path.getsize(fp)])
        except Exception:
            pass
print("FILES " + json.dumps(out), flush=True)
print("=== MODEL LIST DONE (status=done) ===", flush=True)
'''


def curl(args, timeout=25):
    return subprocess.run(['curl', '-s', '-x', PROXY, '--max-time', str(timeout)] + args,
                          capture_output=True, text=True).stdout


def get(path):
    try:
        return json.loads(curl([BASE + path]))
    except Exception:
        return None


st = get('/status')
if not st or st.get('current_job'):
    print('AGENT_NOT_IDLE_ABORT')
    sys.exit(1)
r = curl(['-X', 'POST', BASE + '/jobs', '-H', 'Content-Type: application/json',
          '-d', json.dumps({'name': 'anychip-model-list', 'code': CODE, 'timeout_s': 120})])
jid = json.loads(r).get('id')
print('SUBMIT', r[:160])
final = None
deadline = time.time() + 150
while time.time() < deadline:
    final = get(f'/jobs/{jid}')
    if final and final.get('state') in ('done', 'failed', 'killed', 'dead'):
        break
    time.sleep(2)
print('FINAL_STATE', final.get('state') if final else None, 'EXIT', final.get('exit_code') if final else None)
print((final or {}).get('output_tail') or '')
