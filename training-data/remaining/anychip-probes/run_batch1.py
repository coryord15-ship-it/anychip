#!/usr/bin/env python3
"""Submit AnyChip probes batch 1 to the Windows Joe Link agent v2.0.

Checks /status first (must be idle), submits exactly ONCE, then polls
/jobs/<id> to completion. Writes the full record to batch1_run.json.
Never resubmits: if the POST is ambiguous, it stops and reports.
"""
import json
import subprocess
import sys
import time

PROXY = subprocess.run(['bash', '-c', 'echo "${HTTPS_PROXY%:*}:3130"'],
                       capture_output=True, text=True).stdout.strip()
BASE = "http://<tailscale-ip>:8799"
HERE = "~/workspace/anychip-probes"


def curl(args, timeout=25):
    return subprocess.run(['curl', '-s', '-x', PROXY, '--max-time', str(timeout)] + args,
                          capture_output=True, text=True).stdout


def get(path):
    try:
        return json.loads(curl([BASE + path]))
    except Exception:
        return None


def main():
    st = get('/status')
    print('STATUS', json.dumps(st)[:300], flush=True)
    if not st:
        print('AGENT_UNREACHABLE -- not submitting')
        sys.exit(1)
    if st.get('current_job') is not None or st.get('queue'):
        print('AGENT_BUSY -- not submitting (house rule: one test at a time)')
        sys.exit(1)

    with open(HERE + '/probes.py') as f:
        code = f.read()

    record = {'submitted_name': 'anychip-probes-cpu-batch1'}
    r = curl(['-X', 'POST', BASE + '/jobs', '-H', 'Content-Type: application/json',
              '-d', json.dumps({'name': 'anychip-probes-cpu-batch1',
                                'code': code, 'timeout_s': 600})], timeout=30)
    record['submit_raw'] = r
    try:
        d = json.loads(r)
    except Exception:
        d = {}
    record['submit_response'] = d
    jid = d.get('id')
    record['job_id'] = jid
    if not jid:
        print(json.dumps(record, indent=1))
        print('SUBMIT_AMBIGUOUS -- verifying via /status, NOT resubmitting')
        time.sleep(3)
        st2 = get('/status')
        record['status_after_ambiguous_submit'] = st2
        with open(HERE + '/batch1_run.json', 'w') as f:
            json.dump(record, f, indent=1)
        sys.exit(1)
    print('JOB', jid, flush=True)

    deadline = time.time() + 600
    final = None
    while time.time() < deadline:
        time.sleep(5)
        j = get(f'/jobs/{jid}')
        if j:
            print('POLL', j.get('state'), 'exit=', j.get('exit_code'), flush=True)
            if j.get('state') in ('done', 'failed', 'killed', 'error'):
                final = j
                break
    record['final'] = final
    wd = get('/watch-data')
    record['watch_progress'] = wd.get('progress') if wd else None
    with open(HERE + '/batch1_run.json', 'w') as f:
        json.dump(record, f, indent=1)
    if final:
        print('FINAL_STATE', final.get('state'), 'exit=', final.get('exit_code'))
        print('OUTPUT_TAIL_BEGIN')
        print(final.get('output_tail') or '')
        print('OUTPUT_TAIL_END')
    else:
        print('POLL_TIMEOUT -- job state unknown, see batch1_run.json')
        sys.exit(1)


if __name__ == '__main__':
    main()
