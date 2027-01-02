#!/usr/bin/env python3
"""Collect cells_job10l.json in two chunks (output_tail is capped).
Bookkeeping: does NOT touch activity.json."""
import json
cells = json.load(open("~/discovery-9070xt/cells_job10l.json"))
slim = [{k: c.get(k) for k in ("type", "route", "tf", "err", "operand_rel_rms")} for c in cells]
half = (len(slim) + 1) // 2
print("CELLS_A=" + json.dumps(slim[:half]), flush=True)
pass
