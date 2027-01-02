import json, subprocess, sys, time
PROXY = subprocess.run(['bash', '-c', 'echo "${HTTPS_PROXY%:*}:3130"'],
                       capture_output=True, text=True).stdout.strip()
BASE = "http://<tailscale-ip>:8799"

def curl(args, timeout=30):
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
        jid = d['job_id']; break
    time.sleep(5)
if not jid:
    print('SUBMIT_FAILED', flush=True); sys.exit(1)
print('JOB', jid, flush=True)
start = time.time()
last_state = None
while time.time() - start < max_wait:
    time.sleep(20)
    try:
        d = json.loads(curl([f'{BASE}/status?id={jid}']))
    except Exception:
        continue
    st = d.get('state')
    if st != last_state:
        print(f'[{time.time()-start:7.0f}s] state={st}', flush=True)
        last_state = st
    if st == 'done':
        print(d.get('output_tail') or '', flush=True)
        print('JOB_DONE', flush=True); sys.exit(0)
    if st not in ('running', 'queued', None):
        print('STATE', st, flush=True)
        print(d.get('output_tail') or '', flush=True)
        sys.exit(2)
print('POLL_TIMEOUT', flush=True)
sys.exit(3)
