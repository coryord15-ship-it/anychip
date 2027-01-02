#!/usr/bin/env python3
"""Wait until the four lanes ahead of #28867 are done (deliverable files present)
and the Joe Link agent is idle x3. Exit 5 if the agent sits idle 45 min straight
(preceding lanes done or dead - decide manually). Exit 2 after 12 h."""
import json, os, subprocess, sys, time

PROXY = subprocess.run(['bash', '-c', 'echo "${HTTPS_PROXY%:*}:3130"'],
                       capture_output=True, text=True).stdout.strip()
BASE = "http://<tailscale-ip>:8799"
FILES = [
    "~/workspace/quantizer-doors/RESULTS-door3.md",
    "~/workspace/quantizer-doors/RESULTS-door1.md",
    "~/workspace/contribution-scout-20261227/REPRO-18474.md",
    "~/workspace/contribution-scout-20261227/BISECT-30039.md",
    "~/workspace/contribution-scout-20261227/ISSUE2-VERDICT.md",
]

def get(path):
    try:
        out = subprocess.run(['curl', '-s', '-x', PROXY, '--max-time', '25', BASE + path],
                             capture_output=True, text=True).stdout
        return json.loads(out)
    except Exception:
        return None

t0 = time.time()
idle_streak = 0
sustained_idle = 0
while time.time() - t0 < 12 * 3600:
    missing = [f for f in FILES if not os.path.exists(f)]
    st = get('/status')
    idle = bool(st) and not st.get('current_job') and not st.get('queue')
    idle_streak = idle_streak + 1 if idle else 0
    sustained_idle = sustained_idle + 1 if idle else 0
    print(f"[{time.strftime('%H:%M:%S')}] missing={len(missing)} idle={idle} streak={idle_streak} sustained={sustained_idle} cur={(st or {}).get('current_job')}", flush=True)
    if not missing and idle_streak >= 3:
        print("GATE_OPEN: all lanes done, agent idle"); sys.exit(0)
    if sustained_idle >= 45:
        print("GATE_IDLE45: agent idle 45 min, missing:", missing); sys.exit(5)
    time.sleep(60)
print("GATE_TIMEOUT"); sys.exit(2)
