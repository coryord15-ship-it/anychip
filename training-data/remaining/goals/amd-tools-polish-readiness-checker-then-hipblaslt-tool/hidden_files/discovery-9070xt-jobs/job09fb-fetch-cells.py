#!/usr/bin/env python3
"""Fetch cells_job09f.json (numbers only) from the box discovery dir."""
import json, os, time

def hb(msg):
    print(f"[hb {time.strftime('%H:%M:%S')}] {msg}", flush=True)

ACT = "~/joe-link/activity.json"
def activity(state):
    try:
        with open(ACT, "w") as f:
            json.dump({"device": "9070 XT (gfx1201)",
                       "working_on": "collecting job09f CPU ISA emulations results",
                       "started": time.strftime("%I:%M %p"), "state": state}, f)
    except Exception as e:
        hb(f"activity write failed: {e}")

activity("running")
try:
    p = "~/discovery-9070xt/cells_job09f.json"
    hb(f"file size {os.path.getsize(p)}")
    cells = json.load(open(p))
    slim = [{"type": c["type"], "route": c["route"], "tf": c["tf"], "err": c["err"],
             "opq": c.get("operand_rel_rms")} for c in cells]
    print("CELLS05=" + json.dumps(slim), flush=True)
    hb(f"FETCH DONE ({len(slim)} cells)")
finally:
    activity("done")
