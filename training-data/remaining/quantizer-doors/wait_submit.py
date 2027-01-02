#!/usr/bin/env python3
"""wait_submit.py <name> <bodyfile> <timeout_s> [max_wait_s]
Polls the Joe Link agent until idle with an empty queue, submits the body
as one named job, polls to completion, prints the job output.
Exit 0 iff the job finished with exit_code 0."""
import json, subprocess, sys, time

PROXY = subprocess.run(['bash', '-c', 'echo "${HTTPS_PROXY%:*}:3130"'],
                       capture_output=True, text=True).stdout.strip()
BASE = "http://<tailscale-ip>:8799"

def curl(args, timeout=25):
    return subprocess.run(['curl', '-s', '-x', PROXY, '--max-time', str(timeout)] + args,
                          capture_output=True, text=True).stdout

def get(path):
    try:
        return json.loads(curl([BASE + path]))
    except Exception:
        return None

def main():
    name, bodyfile, timeout_s = sys.argv[1], sys.argv[2], int(sys.argv[3])
    max_wait = int(sys.argv[4]) if len(sys.argv) > 4 else 3600
    with open(bodyfile) as f:
        code = f.read()
    t0 = time.time()
    while True:
        st = get('/status')
        if st and not st.get('current_job') and not st.get('queue'):
            break
        if time.time() - t0 > max_wait:
            print('WAIT_TIMEOUT', json.dumps({k: (st or {}).get(k) for k in ('current_job', 'queue')}))
            sys.exit(3)
        print(f"[{time.strftime('%H:%M:%S')}] busy: current={ (st or {}).get('current_job') } queue={ (st or {}).get('queue') }", flush=True)
        time.sleep(60)
    print('AGENT_IDLE - submitting', name, flush=True)
    r = curl(['-X', 'POST', BASE + '/jobs', '-H', 'Content-Type: application/json',
              '-d', json.dumps({'name': name, 'code': code, 'timeout_s': timeout_s})], timeout=30)
    try:
        jid = json.loads(r).get('id')
    except Exception:
        jid = None
    print('SUBMIT', r[:200], flush=True)
    if not jid:
        print('SUBMIT_FAILED'); sys.exit(1)
    print('JOB_ID', jid, flush=True)
    deadline = time.time() + timeout_s + 600
    last = None
    while time.time() < deadline:
        j = get(f'/jobs/{jid}')
        if j and j.get('state') in ('done', 'failed', 'killed', 'dead'):
            print('=== JOB OUTPUT BEGIN ===')
            print(j.get('output') or j.get('output_tail') or '')
            print('=== JOB OUTPUT END ===')
            print('JOB_STATE', j.get('state'), 'exit', j.get('exit_code'))
            sys.exit(0 if j.get('exit_code') == 0 else 1)
        wd = get('/watch-data')
        prog = ((wd or {}).get('progress') or [])
        if prog and prog != last:
            last = prog
            print('PROGRESS', json.dumps(prog[-1]), flush=True)
        time.sleep(30)
    print('POLL_TIMEOUT'); sys.exit(4)

if __name__ == '__main__':
    main()
