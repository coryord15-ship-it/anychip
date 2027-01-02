#!/usr/bin/env python3
import os, json
os.nice(10)
def out(s=""): print(s, flush=True)
STAGE="/mnt/nvme-stage/model-staging"
res=json.load(open(os.path.join(STAGE,"static-results.json")))
out("=== static-results.json (minus long lists) ===")
r=dict(res)
td=r.pop("tensor_diff",{})
md=r.pop("meta_diff",{})
out(json.dumps(r, indent=1, default=str))
out("=== meta_diff differing values ===")
for k,v in md.get("differing",{}).items():
    out(f"{k}: suspect={v.get('suspect')} | stock={v.get('stock')}")
out("=== tensor_diff summary ===")
for k in ["suspect_n","stock_n","common","changed","unchanged","changed_min_layer","changed_max_layer","changed_by_layer"]:
    out(f"{k} = {td.get(k)}")
out(f"only_suspect ({len(td.get('only_suspect',[]))}) = {td.get('only_suspect')}")
out(f"only_stock ({len(td.get('only_stock',[]))}) = {td.get('only_stock')}")
out(f"changed_names ({len(td.get('changed_names',[]))}) = {td.get('changed_names')}")
out("=== template-diff.txt full ===")
out(open(os.path.join(STAGE,"template-diff.txt")).read())
out("JOB11 DONE")
