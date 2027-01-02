#!/usr/bin/env python3
"""Fetch a results JSON file that a job wrote into the agent dir on the PC.

Usage: fetch_results.py <remote-filename> <local-out.json>

Submits tiny read jobs that print the file in slices (each slice safely
under the agent's output_tail cap) and reassembles the file locally."""
import json
import subprocess
import sys
import time

PROXY = subprocess.run(['bash', '-c', 'echo "${HTTPS_PROXY%:*}:3130"'],
                       capture_output=True, text=True).stdout.strip()
BASE = "http://<tailscale-ip>:8799"
SLICE = 12000

remote_name, local_out = sys.argv[1], sys.argv[2]

CODE_TMPL = '''
import json, os
JOB_DIR = os.getcwd()
AGENT_DIR = os.path.dirname(os.path.dirname(JOB_DIR))
p = os.path.join(AGENT_DIR, __NAME__)
with open(p, "r", encoding="utf-8") as f:
    data = f.read()
start, sl = __START__, __SLICE__
print("SLICE_BEGIN total=%d start=%d" % (len(data), start), flush=True)
print(data[start:start + sl], flush=True)
print("SLICE_END", flush=True)
print("=== FETCH SLICE DONE (status=done) ===", flush=True)
'''


def curl(args, timeout=25):
    return subprocess.run(['curl', '-s', '-x', PROXY, '--max-time', str(timeout)] + args,
                          capture_output=True, text=True).stdout


def get(path):
    try:
        return json.loads(curl([BASE + path]))
    except Exception:
        return None


def run_slice(start):
    st = get('/status')
    if not st or st.get('current_job'):
        raise RuntimeError('agent not idle before slice fetch')
    code = (CODE_TMPL.replace('__NAME__', repr(remote_name))
            .replace('__START__', str(start)).replace('__SLICE__', str(SLICE)))
    r = curl(['-X', 'POST', BASE + '/jobs', '-H', 'Content-Type: application/json',
              '-d', json.dumps({'name': 'fetch-results-slice', 'code': code,
                                'timeout_s': 60})])
    jid = json.loads(r).get('id')
    if not jid:
        raise RuntimeError('slice submit failed: ' + r[:200])
    final = None
    deadline = time.time() + 90
    while time.time() < deadline:
        final = get(f'/jobs/{jid}')
        if final and final.get('state') in ('done', 'failed', 'killed', 'dead'):
            break
        time.sleep(2)
    out = (final or {}).get('output_tail') or ''
    if 'SLICE_BEGIN' not in out:
        raise RuntimeError('slice output missing markers: ' + out[:300])
    head = out.split('SLICE_BEGIN')[1].split('\n', 1)
    meta = head[0].strip()
    total = int(meta.split('total=')[1].split()[0])
    body = head[1].rsplit('SLICE_END', 1)[0]
    # The results files are single-line JSON (no newlines anywhere), so any
    # trailing CR/LF in the slice body is print/agent framing, not content.
    body = body.rstrip('\r\n')
    return total, body


total, first = run_slice(0)
parts = [first]
got = len(first)
print(f'total={total} first_slice={got}')
while got < total:
    _t, part = run_slice(got)
    parts.append(part)
    got += len(part)
    print(f'fetched {got}/{total}')
data = ''.join(parts)
assert len(data) == total, (len(data), total)
parsed = json.loads(data)
with open(local_out, 'w', encoding='utf-8') as fh:
    json.dump(parsed, fh, indent=2)
print('SAVED', local_out, len(data), 'chars')
