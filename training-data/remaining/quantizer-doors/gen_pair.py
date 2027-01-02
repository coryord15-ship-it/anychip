#!/usr/bin/env python3
"""gen_pair.py <shardA> <shardB> <out_filled>
Builds the filled 2-up pair body: embeds the stock door3-build-body.py
filled for each shard (base64) into door3-pair-body.py's __CFG__."""
import base64, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
a, b, out = sys.argv[1], sys.argv[2], sys.argv[3]
build = open(os.path.join(HERE, "door3-build-body.py")).read()
bodies = {}
for s in (a, b):
    cfg = json.dumps({"mode": "shard", "shard": int(s), "nshards": 24})
    bodies[s] = base64.b64encode(build.replace("__CFG__", cfg).encode()).decode()
pair = open(os.path.join(HERE, "door3-pair-body.py")).read()
cfg = json.dumps({"shards": [int(a), int(b)], "bodies_b64": bodies})
open(out, "w").write(pair.replace("__CFG__", cfg))
print("wrote", out)
