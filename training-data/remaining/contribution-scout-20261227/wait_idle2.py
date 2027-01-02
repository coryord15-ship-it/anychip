#!/usr/bin/env python3
"""Detached waiter v2: polls Door 3 driver + agent; writes state file each poll.
State file: wait_state.txt (RUNNING/CLEAR/DRIVER_FAILED/TIMEOUT + timestamp)."""
import json, os, subprocess, time

PROXY = subprocess.run(['bash', '-c', 'echo "${HTTPS_PROXY%:*}:3130"'],
                       capture_output=True, text=True).stdout.strip()
BASE = "http://<tailscale-ip>:8799"
HERE = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(HERE, "wait_state.txt")
DLOG = os.path.expanduser("~/workspace/quantizer-doors/build-driver.log")
DEADLINE = time.time() + 12 * 3600

def write(s):
    with open(STATE, "w") as f:
        f.write(f"{s} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

def get(path):
    try:
        out = subprocess.run(['curl', '-s', '-x', PROXY, '--max-time', '20', BASE + path],
                             capture_output=True, text=True).stdout
        return json.loads(out)
    except Exception:
        return None

def driver_state():
    try:
        txt = open(DLOG).read()
    except Exception:
        return "nolog"
    if "BUILD_ASSEMBLE_FAILED" in txt or "BUILD_STUCK" in txt:
        return "failed"
    if "BUILD_COMPLETE" in txt:
        return "complete"
    return "running"

streak = 0
write("RUNNING started")
while time.time() < DEADLINE:
    ds = driver_state()
    if ds == "failed":
        write("DRIVER_FAILED"); break
    st = get('/status')
    idle = bool(st) and st.get('current_job') is None and not st.get('queue')
    if ds == "complete" and idle:
        streak += 1
        write(f"RUNNING streak={streak}")
        if streak >= 3:
            write("CLEAR"); break
    else:
        streak = 0
        write(f"RUNNING driver={ds} idle={idle}")
    time.sleep(60)
else:
    write("TIMEOUT")
