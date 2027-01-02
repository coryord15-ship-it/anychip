#!/usr/bin/env python3
"""Wave-4 Joe Link driver: submit a script file, poll /status until done.
Usage: w4drive.py <name> <script.py> <max_wait_s>
Prints state transitions; at completion prints the job's output_tail."""
import json, subprocess, sys, time

PROXY = subprocess.run(['bash', '-c', 'echo "${HTTPS_PROXY%:*}:3130"'],
                       capture_output=True, text=True).stdout.strip()
BASE = "http://<tailscale-ip>:8799"

def curl(args, timeout=25):
    return subprocess.run(['curl', '-s', '-x', PROXY, '--max-time', str(timeout)] + args,
                          capture_output=True, text=True).stdout

name, script_path = sys.argv[1], sys.argv[2]
max_wait = int(sys.argv[3]) if len(sys.argv) > 3 else 7000
script = open(script_path).read()

jid = None
for _ in range(60):
    r = curl(['-X', 'POST', BASE + '/submit', '-H', 'Content-Type: application/json',
              '-d', json.dumps({'name': name, 'script': script})])
    try:
        d = json.loads(r)
    except Exception:
        d = {}
    if d.get('job_id'):
        jid = d['job_id']
        break
    time.sleep(5)
if not jid:
    print('SUBMIT_FAILED')
    sys.exit(1)
print('JOB', jid, flush=True)

t0 = time.time()
last_state = None
while time.time() - t0 < max_wait:
    time.sleep(20)
    try:
        d = json.loads(curl([f'{BASE}/status?id={jid}']))
    except Exception:
        continue
    st = d.get('state')
    if st != last_state:
        print(f'[{int(time.time()-t0)}s] state={st}', flush=True)
        last_state = st
    if st == 'done':
        print('=== OUTPUT TAIL ===')
        print(d.get('output_tail') or '')
        sys.exit(0)
    if st not in ('running', 'queued', None):
        print('STATE', st)
        print(d.get('output_tail') or '')
        sys.exit(0)
print('DRIVER_TIMEOUT job may still be running:', jid)
sys.exit(2)
