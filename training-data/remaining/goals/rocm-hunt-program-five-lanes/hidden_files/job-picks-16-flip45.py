#!/usr/bin/env python3
import json, time
PH = "~/joe-link/hunt-picks-phases.json"
d = json.load(open(PH))
d["items"][3]["state"] = "done"
d["items"][3]["note"] = ("Sweeps DONE at all 4 shapes (407 / 842 / 407 / 407 candidates). Sequential tops looked "
  "+20-45% over default - ALL of it clock drift, refuted by A/B. Full tables: ~/hunt-picks/sweep-s*.json on box.")
d["items"][4]["state"] = "done"
d["items"][4]["note"] = ("A/B DONE: every challenger within noise of default (S1 1.002-1.011, S2 1.000-1.015, "
  "S3 1.001-1.003, S4 reversed-orientation set 1.001-1.003). S4's first-pass 1.5-1.7% margins DISCARDED as "
  "inter-job drift (reversed A/B, 21 rounds). No winners.")
d["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
json.dump(d, open(PH, "w"), indent=1)
print("states:", [i["state"] for i in d["items"]])
