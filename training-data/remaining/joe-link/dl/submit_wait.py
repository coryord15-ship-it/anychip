import json, subprocess, sys, time
PROXY = subprocess.run(['bash', '-c', 'echo "${HTTPS_PROXY%:*}:3130"'], capture_output=True, text=True).stdout.strip()
BASE = "http://<tailscale-ip>:8799"

def curl(args, t=25):
    return subprocess.run(['curl', '-s', '-x', PROXY, '--max-time', str(t)] + args,
                          capture_output=True, text=True).stdout

name, scriptfile = sys.argv[1], sys.argv[2]
with open(scriptfile) as f:
    script = f.read()
jid = None
deadline = time.time() + 3000  # up to 50 min waiting for a free slot
while time.time() < deadline:
    r = curl(['-X', 'POST', BASE + '/submit', '-H', 'Content-Type: application/json',
              '-d', json.dumps({'name': name, 'script': script})])
    try:
        d = json.loads(r)
    except Exception:
        d = {}
    if d.get('job_id'):
        jid = d['job_id']
        break
    time.sleep(10)
if not jid:
    print('SUBMIT_FAILED')
    sys.exit(1)
print('JOB_ID', jid, flush=True)
last_tail = ''
while time.time() < deadline + 1500:
    time.sleep(5)
    try:
        d = json.loads(curl([f'{BASE}/status?id={jid}']))
    except Exception:
        continue
    tail = d.get('output_tail') or ''
    if tail != last_tail:
        last_tail = tail
    if d.get('state') not in ('running', 'queued', None):
        print('STATE', d.get('state'))
        print(tail)
        sys.exit(0)
print('TIMEOUT')
print(last_tail)
sys.exit(1)
