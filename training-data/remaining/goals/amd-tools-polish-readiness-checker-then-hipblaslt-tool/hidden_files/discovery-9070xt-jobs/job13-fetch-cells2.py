#!/usr/bin/env python3
"""Collect cells_job13.json in two chunks. Bookkeeping: no activity writes."""
import json
cells = json.load(open("~/discovery-9070xt/cells_job13.json"))
slim = [{k: c.get(k) for k in ("type", "route", "tf", "err", "operand_rel_rms")} for c in cells]
half = (len(slim) + 1) // 2
print("CELLS_A=" + json.dumps(slim[:half]), flush=True)
pass
