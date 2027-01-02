#!/usr/bin/env python3
"""Generic Joe Link submit/poll driver: jl_submit.py NAME CODEFILE TIMEOUT_S [POLL_S]
Verifies the agent is idle before submitting; submits exactly once; polls
to completion; prints final state and output tail."""
import json
import subprocess
import sys
import time

PROXY = subprocess.run(['bash', '-c', 'echo "${HTTPS_PROXY%:*}:3130"'],
                       capture_output=True, text=True).stdout.strip()
BASE = "http://<tailscale-ip>:8799"


def curl(args, timeout=25):
    return subprocess.run(['curl', '-s', '-x', PROXY, '--max-time',
                           str(timeout)] + args,
                          capture_output=True, text=True).stdout


def get(path):
    try:
        return json.loads(curl([BASE + path]))
    except Exception:
        return None


def main():
    name, codefile = sys.argv[1], sys.argv[2]
    timeout_s = int(sys.argv[3])
    poll_s = int(sys.argv[4]) if len(sys.argv) > 4 else timeout_s + 300
    with open(codefile, encoding='utf-8') as fh:
        code = fh.read()
    st = get('/status')
    print('STATUS_BEFORE', json.dumps({k: st.get(k) for k in
          ('current_job', 'queue', 'version')}) if st else None)
    if not st or st.get('current_job') or st.get('queue'):
        print('AGENT_NOT_IDLE_ABORT')
        sys.exit(1)
    r = curl(['-X', 'POST', BASE + '/jobs', '-H',
              'Content-Type: application/json',
              '-d', json.dumps({'name': name, 'code': code,
                                'timeout_s': timeout_s})], timeout=30)
    try:
        d = json.loads(r)
    except Exception:
        d = {}
    jid = d.get('id')
    print('SUBMIT', r[:300])
    if not jid:
        print('SUBMIT_FAILED')
        sys.exit(1)
    print('JOB_ID', jid)
    final = None
    deadline = time.time() + poll_s
    last_state = None
    while time.time() < deadline:
        final = get(f'/jobs/{jid}')
        if final:
            if final.get('state') != last_state:
                print('STATE', final.get('state'), flush=True)
                last_state = final.get('state')
            if final.get('state') in ('done', 'failed', 'killed', 'dead'):
                break
        time.sleep(5)
    print('FINAL_STATE', final.get('state') if final else None,
          'EXIT', final.get('exit_code') if final else None)
    print('JOB_OUTPUT_TAIL:')
    print((final or {}).get('output_tail') or '')
    st2 = get('/status')
    print('STATUS_AFTER', json.dumps({k: st2.get(k) for k in
          ('current_job', 'queue')}) if st2 else None)


main()
