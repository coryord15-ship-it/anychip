#!/usr/bin/env python3
"""Add the power_state_hold card (19) to the watch-page queue if absent.
Submits exactly one small job; verifies via /watch-data afterwards."""
import json
import subprocess
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

PROXY = subprocess.run(['bash', '-c', 'echo "${HTTPS_PROXY%:*}:3130"'],
                       capture_output=True, text=True).stdout.strip()
BASE = "http://<tailscale-ip>:8799"

NAME = "19. Power-state hold probe - clocks under sustained load"
NOTE = ("QUEUED Dec 26 - does each card HOLD its top clocks under a "
        "sustained real compute load, or sag (the NVIDIA P2 question)? "
        "ADL clocks sampled during a 70 s GEMV burn per card.")
assert len(NOTE) <= 200, len(NOTE)

now_et = datetime.now(ZoneInfo("America/New_York"))
stamp = now_et.strftime('%b %d, %I:%M %p').replace(' 0', ' ', 1)
stamp = stamp.replace(', 0', ', ')

CODE = '''
import json, os
JOB_DIR = os.getcwd()
AGENT_DIR = os.path.dirname(os.path.dirname(JOB_DIR))
p = os.path.join(AGENT_DIR, "queue.json")
with open(p, "r", encoding="utf-8") as f:
    data = json.load(f)
hit = None
for it in data["items"]:
    if it["name"].startswith("19."):
        hit = it
if hit is None:
    hit = {"name": %r, "status": "queued", "note": %r}
    data["items"].append(hit)
data["updated"] = %r
tmp = p + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=1, ensure_ascii=False)
os.replace(tmp, p)
print("CARD " + json.dumps(hit), flush=True)
print("=== PSTATE ADD CARD DONE (status=done) ===", flush=True)
''' % (NAME, NOTE, stamp)


def curl(args, timeout=25):
    return subprocess.run(['curl', '-s', '-x', PROXY, '--max-time',
                           str(timeout)] + args,
                          capture_output=True, text=True).stdout


def get(path):
    try:
        return json.loads(curl([BASE + path]))
    except Exception:
        return None


st = get('/status')
if not st or st.get('current_job') or st.get('queue'):
    print('AGENT_NOT_IDLE_ABORT', st)
    sys.exit(1)
r = curl(['-X', 'POST', BASE + '/jobs', '-H', 'Content-Type: application/json',
          '-d', json.dumps({'name': 'pstate-add-card', 'code': CODE,
                            'timeout_s': 60})], timeout=30)
jid = json.loads(r).get('id')
print('SUBMIT', r[:200])
final = None
deadline = time.time() + 90
while time.time() < deadline:
    final = get(f'/jobs/{jid}')
    if final and final.get('state') in ('done', 'failed', 'killed', 'dead'):
        break
    time.sleep(2)
print('FINAL', final.get('state') if final else None,
      'EXIT', final.get('exit_code') if final else None)
print((final or {}).get('output_tail') or '')
wd = get('/watch-data')
q = (wd or {}).get('queue') or {}
for it in q.get('items', []):
    if it.get('name', '').startswith('19.'):
        print('SERVED [%s] %s :: %s' % (it.get('status'), it.get('name'),
                                        it.get('note')))
