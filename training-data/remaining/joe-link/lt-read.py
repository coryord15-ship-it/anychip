import json, subprocess, sys, time
PROXY = subprocess.run(['bash','-c','echo "${HTTPS_PROXY%:*}:3130"'],capture_output=True,text=True).stdout.strip()
BASE = "http://<tailscale-ip>:8799"
def curl(args, timeout=20):
    return subprocess.run(['curl','-s','-x',PROXY,'--max-time',str(timeout)]+args,capture_output=True,text=True).stdout
a, b = int(sys.argv[1]), int(sys.argv[2])
script = ("lines=open('~/joe-link/joe-link-linux.py').read().split(chr(10))\n"
          f"for i in range({a-1},{b}):\n    print(str(i+1)+'|'+lines[i])")
jid = None
for attempt in range(30):
    r = curl(['-X','POST',BASE+'/submit','-H','Content-Type: application/json','-d',json.dumps({'name':f'lt-read-{a}-{b}','script':script})])
    try:
        d = json.loads(r)
    except Exception:
        d = {}
    if d.get('job_id'):
        jid = d['job_id']; break
    time.sleep(4)
if not jid:
    print('SUBMIT_FAILED'); sys.exit(1)
for _ in range(40):
    time.sleep(2)
    d = json.loads(curl([f'{BASE}/status?id={jid}']))
    if d.get('state') == 'done':
        out = d.get('output_tail') or ''
        open(f'~/workspace/joe-link/lt-lines-{a}-{b}.txt','w').write(out)
        print(f'{a}-{b}: {len(out)} chars saved')
        sys.exit(0)
print('TIMEOUT'); sys.exit(1)
