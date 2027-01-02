#!/usr/bin/env python3
import os, json
os.nice(10)
def out(s=""): print(s, flush=True)
STAGE="/mnt/nvme-stage/model-staging"
out("=== tensor-diff-summary.json ===")
td=json.load(open(os.path.join(STAGE,"tensor-diff-summary.json")))
for k in ["suspect_n","stock_n","stock1_n","stock2_n","common","changed","unchanged","changed_min_layer","changed_max_layer","changed_by_layer","dup_across_shards"]:
    out(f"{k} = {td.get(k)}")
out(f"errors = {json.dumps(td.get('errors'))[:400]}")
out(f"only_suspect ({len(td.get('only_suspect',[]))}) = {td.get('only_suspect')}")
out(f"only_stock ({len(td.get('only_stock',[]))}) = {td.get('only_stock')}")
out(f"changed_names ({len(td.get('changed_names',[]))}) = {td.get('changed_names')}")
out("=== metadata differing (recomputed) ===")
sm=json.load(open(os.path.join(STAGE,"metadata-suspect.json")))
tm=json.load(open(os.path.join(STAGE,"metadata-stock.json")))
out(f"only_suspect={sorted(set(sm)-set(tm))}")
out(f"only_stock={sorted(set(tm)-set(sm))}")
for k in sorted(set(sm)&set(tm)):
    if str(sm[k])!=str(tm[k]): out(f"DIFF {k}: suspect={str(sm[k])[:300]} | stock={str(tm[k])[:300]}")
out("=== template-diff.txt full ===")
out(open(os.path.join(STAGE,"template-diff.txt")).read())
out("=== tensors-run.log tail ===")
lines=open(os.path.join(STAGE,"tensors-run.log")).read().splitlines()
out("\n".join(lines[-6:]))
out("JOB14 DONE")
