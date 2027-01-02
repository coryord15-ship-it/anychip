#!/usr/bin/env python3
"""Lane 4 job08: agreement + delta table for trunkmix vs campaign baselines,
computed from phase2/results JSONs (campaign method: mean per-prompt
word-match over min length vs the baseline's generations).
Also flips tab step 3 (grade) to done with the C1/C2 verdict."""
import json, os
os.nice(10)
RES = "/mnt/nvme-stage/auth-work/phase2/results"
PH = "~/joe-link/hunt-trunk-phases.json"
def flip(i, state, note):
    try:
        d = json.load(open(PH)); d["items"][i]["state"] = state; d["items"][i]["note"] = note
        import time; d["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(PH, "w"), indent=1)
    except Exception as e: print(f"FLIP FAIL {e}", flush=True)
def agree(a, b):
    wa, wb = a.split(), b.split(); n = min(len(wa), len(wb))
    return sum(1 for i in range(n) if wa[i] == wb[i]) / n if n else 0.0
notes = []
ok = True
for cfg in ["C1", "C2", "C3"]:
    bp, cp = f"{RES}/{cfg}__baseline.json", f"{RES}/{cfg}__trunkmix.json"
    if not os.path.exists(cp):
        print(f"{cfg}: trunkmix NOT RUN"); continue
    base = json.load(open(bp)); cand = json.load(open(cp))
    scores = [agree(g1, g2) for g1, g2 in zip(base["generations"], cand["generations"])]
    agr = sum(scores) / len(scores)
    delta = (cand["ppl"] - base["ppl"]) / base["ppl"] * 100
    auth = delta <= 5.0 and agr >= 0.50
    ok = ok and auth
    print(f"{cfg}: ppl base={base['ppl']:.4f} trunkmix={cand['ppl']:.4f} delta={delta:+.2f}% agreement={agr:.3f} per-prompt={[round(s,2) for s in scores]} pp={cand.get('pp_tps')} tg={cand.get('tg_tps')} netwatch={cand.get('network_watch_destinations')} AUTHENTICATED={auth}")
    notes.append(f"{cfg} PPL {cand['ppl']:.4f} ({delta:+.2f}%), agr {agr:.3f}")
if ok and notes:
    flip(3, "done", "trunkmix AUTHENTICATED in graded configs (campaign tolerance dPPL<=+5%, agr>=0.50): " + "; ".join(notes) + ". C4 NOT RUN - iGPU excluded from this lane by rule. Full table in the lane record.")
else:
    flip(3, "failed", "trunkmix grading did not authenticate on all graded configs: " + "; ".join(notes))
print("JOB08 DONE")
