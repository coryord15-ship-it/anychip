#!/usr/bin/env python3
"""Flip a watch-page queue card (matched by name prefix) to a new
status/note. Usage: queue_card_generic.py <prefix> <status> <note>.
Submits exactly one small job that edits queue.json in place on the PC,
then verifies via /watch-data."""
import json
import subprocess
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

PROXY = subprocess.run(['bash', '-c', 'echo "${HTTPS_PROXY%:*}:3130"'],
                       capture_output=True, text=True).stdout.strip()
BASE = "http://<tailscale-ip>:8799"

prefix, status, note = sys.argv[1], sys.argv[2], sys.argv[3]
assert status in ("done", "running", "building", "review", "blocked", "queued")
assert len(note) <= 200, len(note)

_now = datetime.now(ZoneInfo("America/New_York"))
STAMP = _now.strftime('%b %d, %I:%M %p').replace(' 0', ' ', 1).replace(', 0', ', ')

CODE = '''
import json, os
JOB_DIR = os.getcwd()
AGENT_DIR = os.path.dirname(os.path.dirname(JOB_DIR))
p = os.path.join(AGENT_DIR, "queue.json")
with open(p, "r", encoding="utf-8") as f:
    data = json.load(f)
hit = None
for it in data["items"]:
    if it["name"].startswith(%r):
        it["status"] = %r
        it["note"] = %r
        hit = it
data["updated"] = %r
tmp = p + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=1, ensure_ascii=False)
os.replace(tmp, p)
print("CARD " + json.dumps(hit), flush=True)
print("=== QUEUE CARD UPDATE DONE (status=done) ===", flush=True)
''' % (prefix, status, note, STAMP)


def curl(args, timeout=25):
    return subprocess.run(['curl', '-s', '-x', PROXY, '--max-time', str(timeout)] + args,
                          capture_output=True, text=True).stdout


def get(path):
    try:
        return json.loads(curl([BASE + path]))
    except Exception:
        return None


st = get('/status')
print('STATUS_BEFORE', json.dumps({k: st.get(k) for k in ('current_job', 'queue')}) if st else None)
if not st or st.get('current_job'):
    print('AGENT_NOT_IDLE_ABORT')
    sys.exit(1)
r = curl(['-X', 'POST', BASE + '/jobs', '-H', 'Content-Type: application/json',
          '-d', json.dumps({'name': 'queue-card-update-' + prefix.split('.')[0], 'code': CODE, 'timeout_s': 60})])
try:
    jid = json.loads(r).get('id')
except Exception:
    jid = None
print('SUBMIT', r[:160])
if not jid:
    print('SUBMIT_FAILED')
    sys.exit(1)
final = None
deadline = time.time() + 90
while time.time() < deadline:
    final = get(f'/jobs/{jid}')
    if final and final.get('state') in ('done', 'failed', 'killed', 'dead'):
        break
    time.sleep(2)
print('FINAL_STATE', final.get('state') if final else None, 'EXIT', final.get('exit_code') if final else None)
print((final or {}).get('output_tail') or '')
time.sleep(1)
wd = get('/watch-data')
q = (wd or {}).get('queue') or {}
for it in q.get('items', []):
    if str(it.get('name', '')).startswith(prefix):
        print('SERVED_CARD', json.dumps(it))
print('SERVED_UPDATED', q.get('updated'))
