#!/usr/bin/env python3
"""Collect cells_job10m.json from the box work dir (slim fields, full precision).
Bookkeeping step: does NOT touch activity.json - the device field names the
device under measurement only, and no probe is running during collection."""
import json
cells = json.load(open("~/discovery-9070xt/cells_job10m.json"))
slim = [{k: c.get(k) for k in ("type", "route", "tf", "err", "operand_rel_rms")} for c in cells]
print("CELLS05=" + json.dumps(slim), flush=True)
