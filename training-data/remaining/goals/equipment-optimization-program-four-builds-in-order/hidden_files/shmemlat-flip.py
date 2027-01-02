import json, sys, datetime
# usage: flip.py <state updates json file>  -- run ON BOX: writes ~/joe-link/opt-shmemlat-phases.json
upd = json.load(open(sys.argv[1]))
p = "~/joe-link/opt-shmemlat-phases.json"
d = json.load(open(p))
if "headline" in upd: d["headline"] = upd["headline"]
for i, it in enumerate(upd.get("items", [])):
    if it is None: continue
    d["items"][i].update(it)
d["updated"] = datetime.datetime.now().isoformat(timespec="seconds")
open(p, "w").write(json.dumps(d) + "\n")
print("FLIPPED", p, d["updated"])
