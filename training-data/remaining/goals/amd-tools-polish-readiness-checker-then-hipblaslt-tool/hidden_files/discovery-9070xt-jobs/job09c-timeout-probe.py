#!/usr/bin/env python3
"""Timeout probe: heartbeat every 20 s for 420 s, no heavy compute.
Determines whether the agent enforces a ~300 s job budget."""
import json, os, time

def hb(msg):
    print(f"[hb {time.strftime('%H:%M:%S')}] {msg}", flush=True)

ACT = "~/joe-link/activity.json"
try:
    with open(ACT, "w") as f:
        json.dump({"device": "coordinator", "working_on": "agent timeout probe",
                   "started": time.strftime("%I:%M %p"), "state": "running",
                   "progress": "step 1 of 1 - timeout probe"}, f)
except Exception:
    pass
t0 = time.time()
for i in range(21):
    hb(f"tick {i} elapsed={time.time()-t0:.0f}s")
    time.sleep(20)
hb("PROBE COMPLETE - survived 420 s")
try:
    with open(ACT, "w") as f:
        json.dump({"device": "coordinator", "working_on": "agent timeout probe complete",
                   "started": time.strftime("%I:%M %p"), "state": "done"}, f)
except Exception:
    pass
