#!/usr/bin/env python3
"""Wait until the Door 3 build driver has finished AND the Windows Joe Link
agent is sustainably idle (no current job, empty queue, 3 polls ~60s apart).
Exits 0 when clear, 2 on driver failure, 3 on timeout (6 h)."""
import json, os, subprocess, sys, time

PROXY = os.environ.get("HTTPS_PROXY", "").rsplit(":", 1)[0] + ":3130"
STATUS = "http://<tailscale-ip>:8799/status"
DLOG = os.path.expanduser("~/workspace/quantizer-doors/build-driver.log")
DEADLINE = time.time() + 6 * 3600

def agent_status():
    try:
        out = subprocess.run(["curl", "-s", "-m", "15", "-x", PROXY, STATUS],
                             capture_output=True, text=True, timeout=30).stdout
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

idle_streak = 0
while time.time() < DEADLINE:
    ds = driver_state()
    if ds == "failed":
        print("DRIVER_FAILED", flush=True); sys.exit(2)
    st = agent_status()
    idle = bool(st) and st.get("current_job") is None and not st.get("queue")
    if ds == "complete" and idle:
        idle_streak += 1
        print(f"idle poll {idle_streak}: driver complete, agent idle", flush=True)
        if idle_streak >= 3:
            print("CLEAR_TO_PROCEED", flush=True); sys.exit(0)
    else:
        if idle_streak:
            print(f"streak reset (driver={ds}, idle={idle})", flush=True)
        idle_streak = 0
    time.sleep(60)
print("TIMEOUT", flush=True); sys.exit(3)
