#!/usr/bin/env python3
"""Wait until Cory's Windows Joe Link agent is durably idle.

Polls /status via the Tailscale proxy every POLL_S seconds. 'Idle' means
current_job is null/absent AND queue is empty. Requires NEED consecutive
idle polls (~10 min sustained) so we don't fire in a gap between another
lane's sequential jobs. Unreachable agent counts as NOT idle (resets the
streak) — per the outage rule, unreachable != down, and for queue
purposes it means 'not clear'.

Exit 0 = sustained idle reached. Exit 2 = max wait exceeded.
Logs one line per poll to queue-wait.log beside this script.
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "queue-wait.log")
POLL_S = 120
NEED = 5
MAX_S = 5 * 24 * 3600  # 5 days


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    with open(LOG, "a") as f:
        f.write(line + "\n")


def poll():
    proxy = os.environ.get("HTTPS_PROXY", "").rsplit(":", 1)[0] + ":3130"
    try:
        out = subprocess.run(
            ["curl", "-s", "-x", proxy, "-m", "20",
             "http://<tailscale-ip>:8799/status"],
            capture_output=True, text=True, timeout=30,
        )
        data = json.loads(out.stdout)
        job = data.get("current_job")
        queue = data.get("queue") or []
        return job, queue
    except Exception as e:
        return f"UNREACHABLE({type(e).__name__})", None


def main():
    log(f"waiter start: need {NEED} consecutive idle polls every {POLL_S}s")
    start = time.time()
    streak = 0
    last_state = None
    while time.time() - start < MAX_S:
        job, queue = poll()
        idle = (job is None) and (queue == [])
        state = f"job={job} queue={queue}"
        if idle:
            streak += 1
            log(f"idle poll {streak}/{NEED}")
            if streak >= NEED:
                log("SUSTAINED IDLE reached")
                print("SUSTAINED_IDLE", flush=True)
                return 0
        else:
            if streak or state != last_state:
                log(f"busy: {state}")
            streak = 0
        last_state = state
        time.sleep(POLL_S)
    log("max wait exceeded")
    print("TIMEOUT", flush=True)
    return 2


if __name__ == "__main__":
    sys.exit(main())
