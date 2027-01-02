#!/usr/bin/env python3
"""Wait for the Door 3 lane to be FINISHED (its RESULTS file written) AND the
Windows Joe Link agent idle (no current job, empty queue) sustained 300 s,
then submit the #18474 repro job and poll it to completion.

Gate rationale: Door 3 submits shards sequentially with idle-looking gaps
between them; a bare idle instant is not the lane being done. RESULTS-door3.md
is the lane's own terminal deliverable. The disk-inventory job is light and
read-only; it only delays the sustained-idle window, which is fine.
"""
import json, os, subprocess, sys, time

PROXY = subprocess.run(['bash', '-c', 'echo "${HTTPS_PROXY%:*}:3130"'],
                       capture_output=True, text=True).stdout.strip()
BASE = "http://<tailscale-ip>:8799"
RESULTS = os.path.expanduser("~/workspace/quantizer-doors/RESULTS-door3.md")
BODY = os.path.expanduser("~/workspace/contribution-scout-20261227/repro18474_job_filled.py")
LOG = os.path.expanduser("~/workspace/contribution-scout-20261227/repro18474-wait.log")
NAME = "repro-18474"
TIMEOUT_S = 5400
IDLE_NEED = 300
MAX_WAIT = 8 * 3600

def log(msg):
    line = f"[{time.strftime('%F %T')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")

def curl(args, timeout=25):
    return subprocess.run(['curl', '-s', '-x', PROXY, '--max-time', str(timeout)] + args,
                          capture_output=True, text=True).stdout

def get(path):
    try:
        return json.loads(curl([BASE + path]))
    except Exception:
        return None

def main():
    with open(BODY) as f:
        code = f.read()
    t0 = time.time()
    idle_since = None
    last_note = 0
    while True:
        if time.time() - t0 > MAX_WAIT:
            log("WAIT_TIMEOUT: Door 3 lane never cleared in 8h")
            sys.exit(3)
        results_done = os.path.exists(RESULTS)
        if not results_done:
            # Lane's own step-state reaching phase=done also counts as the
            # lane being finished (RESULTS file is written by the worker's
            # final report step, which may lag or run VM-side).
            try:
                with open(os.path.expanduser("~/workspace/quantizer-doors/door3-step-state.json")) as sf:
                    results_done = json.load(sf).get("phase") == "done"
            except Exception:
                pass
        st = get('/status')
        busy = (st is None) or bool(st.get('current_job')) or bool(st.get('queue'))
        if results_done and not busy:
            if idle_since is None:
                idle_since = time.time()
                log("gate met (RESULTS-door3.md present + agent idle); sustained-idle window start")
            elif time.time() - idle_since >= IDLE_NEED:
                log(f"sustained idle {int(time.time()-idle_since)}s; submitting {NAME}")
                break
        else:
            if idle_since is not None:
                log(f"window reset: results_done={results_done} busy={busy} "
                    f"current={(st or {}).get('current_job')} queue={(st or {}).get('queue')}")
            idle_since = None
            if time.time() - last_note > 600:
                last_note = time.time()
                log(f"waiting: results_done={results_done} current={(st or {}).get('current_job')} "
                    f"queue={(st or {}).get('queue')}")
        time.sleep(60)

    # final re-verify immediately before firing
    st = get('/status')
    if not st or st.get('current_job') or st.get('queue'):
        log(f"ABORT: agent became busy at fire time: {st}")
        sys.exit(4)
    r = curl(['-X', 'POST', BASE + '/jobs', '-H', 'Content-Type: application/json',
              '-d', json.dumps({'name': NAME, 'code': code, 'timeout_s': TIMEOUT_S})], timeout=30)
    try:
        jid = json.loads(r).get('id')
    except Exception:
        jid = None
    log(f"SUBMIT resp={r[:200]}")
    if not jid:
        log("SUBMIT_FAILED")
        sys.exit(1)
    log(f"JOB_ID {jid}")
    deadline = time.time() + TIMEOUT_S + 900
    last_prog = None
    while time.time() < deadline:
        j = get(f'/jobs/{jid}')
        if j and j.get('state') in ('done', 'failed', 'killed', 'dead'):
            print('=== JOB OUTPUT BEGIN ===', flush=True)
            print(j.get('output') or j.get('output_tail') or '', flush=True)
            print('=== JOB OUTPUT END ===', flush=True)
            log(f"JOB_STATE {j.get('state')} exit={j.get('exit_code')}")
            sys.exit(0 if j.get('exit_code') == 0 else 1)
        wd = get('/watch-data')
        prog = ((wd or {}).get('progress') or [])
        if prog and prog != last_prog:
            last_prog = prog
            log(f"PROGRESS {json.dumps(prog[-1])}")
        time.sleep(30)
    log("POLL_TIMEOUT")
    sys.exit(5)

if __name__ == '__main__':
    main()
