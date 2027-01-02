#!/usr/bin/env python3
"""Hunt closeout flip: Lane 4 TRUNK FORMAT (plan item index 5) -> done with
verdict note; closeout (index 6) -> done."""
import json, os, time
os.nice(10)
P = "~/joe-link/hunt-plan-phases.json"
d = json.load(open(P))
d["items"][5]["state"] = "done"
d["items"][5]["note"] = ("VERDICT: trunkmix v1 AUTHENTICATED in C1/C2/C3 (agreement 0.928 - highest of any "
                         "Phase-2 file, no outlier prompt; C4 not run, iGPU excluded by rule). Long-task: "
                         "both files completed in full, no collapse; trunkmix used 16% FEWER words than the "
                         "stock champion - no bad-trunk signature. The split buys generation fidelity, not "
                         "perplexity: best pure formats still win on PPL alone. "
                         "Record: record-lane4-trunk-format.md.")
d["items"][6]["state"] = "done"
d["items"][6]["note"] = ("All five lanes complete; five standalone records in the goal's hidden_files; "
                         "no approval-class action taken by the whole program (nothing installed, nothing "
                         "deleted; APPROVALS WAITING list is empty). Tabs stay up until Cory moves on.")
d["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
json.dump(d, open(P, "w"), indent=1)
print("plan flips written:", [(i["name"][:38], i["state"]) for i in d["items"][5:7]], flush=True)
print("FLIP DONE")
