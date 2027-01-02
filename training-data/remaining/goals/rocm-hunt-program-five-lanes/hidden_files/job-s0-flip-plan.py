#!/usr/bin/env python3
"""Hunt Step 0 closeout flip: plan item 1 (Step 0) -> done (tabs verified live
via /hunt/<key> routes), plan item 2 (Lane 3 rollup) -> running."""
import json, os, time
os.nice(10)
P = "~/joe-link/hunt-plan-phases.json"
d = json.load(open(P))
d["items"][0]["state"] = "done"
d["items"][0]["note"] = ("Plan file hunt-plan.md written; all six tabs verified live via their "
                         "/hunt/<key> routes with full step lists (plan 7, picks 8, fuzz 11, "
                         "libs 12, diff 8, trunk 7). Page backup: joe-link-linux.py.bak-20261214-hunt-tabs.")
d["items"][1]["state"] = "running"
d["items"][1]["note"] = "Lane 3 coordinator launched Dec 14, 2026, ~1:55 AM EST."
d["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
json.dump(d, open(P, "w"), indent=1)
print("plan flips written:", [(i["name"][:40], i["state"]) for i in d["items"][:2]], flush=True)
print("FLIP DONE")
