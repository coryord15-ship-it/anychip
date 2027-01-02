#!/usr/bin/env python3
"""Hunt rollup flip: Lane 2 LIBRARIES (plan item index 3) -> done with verdict
note; Lane 5 UPSTREAM DIFF (index 4) -> running."""
import json, os, time
os.nice(10)
P = "~/joe-link/hunt-plan-phases.json"
d = json.load(open(P))
d["items"][3]["state"] = "done"
d["items"][3]["note"] = ("VERDICT: gfx1201 healthy across all five libraries (present, runs, correct). "
                         "gfx1010: only hipFFT works, via runtime compilation; hipSOLVER / rocSPARSE / "
                         "rocRAND segfault and MIOpen aborts - all four ship zero gfx1010 code in stock and "
                         "fail as crashes, never clean errors. No wrong answers anywhere. "
                         "Record: record-lane2-libraries.md.")
d["items"][4]["state"] = "running"
d["items"][4]["note"] = "Lane 5 coordinator launched Dec 14, 2026, ~2:41 AM EST."
d["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
json.dump(d, open(P, "w"), indent=1)
print("plan flips written:", [(i["name"][:38], i["state"]) for i in d["items"][3:5]], flush=True)
print("FLIP DONE")
