#!/usr/bin/env python3
"""Hunt rollup flip: Lane 1 FUZZ (plan item index 2) -> done with verdict note;
Lane 2 LIBRARIES (index 3) -> running."""
import json, os, time
os.nice(10)
P = "~/joe-link/hunt-plan-phases.json"
d = json.load(open(P))
d["items"][2]["state"] = "done"
d["items"][2]["note"] = ("VERDICT: gfx1010 dot4 is a dead instruction (forced run returns zeros - BUG, "
                         "confirmed twice); gfx1201 dot4 always executes unsigned x unsigned (documented "
                         "hardware, but LLVM silently encodes the signed mnemonic to unsigned - a trap); "
                         "gfx1036 fully correct. Conversions exact on finite values on all three cards. "
                         "gfx1201 FP8: hardware convert sends overflow to NaN while the library type "
                         "saturates - mixing paths changes semantics. Record: record-lane1-fuzz.md.")
d["items"][3]["state"] = "running"
d["items"][3]["note"] = "Lane 2 coordinator launched Dec 14, 2026, ~2:27 AM EST."
d["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
json.dump(d, open(P, "w"), indent=1)
print("plan flips written:", [(i["name"][:38], i["state"]) for i in d["items"][2:4]], flush=True)
print("FLIP DONE")
