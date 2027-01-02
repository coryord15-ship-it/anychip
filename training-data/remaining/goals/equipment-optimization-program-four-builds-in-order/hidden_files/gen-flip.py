import json, sys
hf = "~/workspace/goals/equipment-optimization-program-four-builds-in-order/hidden_files"
ph = json.load(open(hf + "/champion-phases.json"))
# args: idx=state,idx=state... plus optional note idx:text
for a in sys.argv[1:]:
    if a.startswith("note"):
        i, t = a[4:].split(":", 1); ph["items"][int(i)]["note"] = t
    else:
        i, s = a.split("="); ph["items"][int(i)]["state"] = s
json.dump(ph, open(hf + "/champion-phases.json", "w"), indent=1)
job = "import json\nP='~/joe-link/opt-champion-phases.json'\nD=" + repr(ph) + "\nopen(P,'w').write(json.dumps(D)+'\\n')\nprint('FLIPPED', [i['state'] for i in D['items']])\nimport time; print('HOLD',flush=True); time.sleep(10)\n"
name = sys.argv[0]
open(hf + "/job-opt-remain-champion-flipX.py", "w").write(job)
print("mirror updated + flip job written")
