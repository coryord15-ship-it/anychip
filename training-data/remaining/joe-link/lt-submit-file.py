import json, subprocess, sys, time
PROXY = subprocess.run(['bash', '-c', 'echo "${HTTPS_PROXY%:*}:3130"'],
                       capture_output=True, text=True).stdout.strip()
BASE = "http://<tailscale-ip>:8799"

def curl(args):
    return subprocess.run(['curl', '-s', '-x', PROXY, '--max-time', '20'] + args,
                          capture_output=True, text=True).stdout

name = sys.argv[1]
script = open(sys.argv[2]).read()
jid = None
for attempt in range(120):
    r = curl(['-X', 'POST', BASE + '/submit', '-H', 'Content-Type: application/json',
              '-d', json.dumps({'name': name, 'script': script})])
    try:
        d = json.loads(r)
    except Exception:
        d = {}
    if d.get('job_id'):
        jid = d['job_id']
        break
    time.sleep(3)
if not jid:
    print('SUBMIT_FAILED')
    sys.exit(1)
print('JOB', jid)
for _ in range(150):
    time.sleep(2)
    try:
        d = json.loads(curl([f'{BASE}/status?id={jid}']))
    except Exception:
        continue
    if d.get('state') == 'done':
        print(d.get('output_tail') or '')
        sys.exit(0)
    if d.get('state') not in ('running', 'queued', None):
        print('STATE', d.get('state'))
        print(d.get('output_tail') or '')
        sys.exit(0)
print('TIMEOUT')
sys.exit(1)
