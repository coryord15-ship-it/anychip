#!/usr/bin/env python3
"""Lane 4 job10: closeout tab flips - long-task note refined with the
scored numbers (job09d), compare step done, record step done."""
import json, os, time
os.nice(10)
PH = "~/joe-link/hunt-trunk-phases.json"
d = json.load(open(PH))
def setf(i, state, note):
    d["items"][i]["state"] = state; d["items"][i]["note"] = note
setf(4, "done", "Long-task check: BOTH files completed the identical 40-item structured task in full (12/10/10/8, sequential, closing line emitted). trunkmix 1,062 words vs stock champion 1,257 words (-16% - the opposite of the article's bad-trunk 2x-token signature); tail unique-line ratio 1.0 and 8-gram repetition 0.0 on BOTH; no collapse. Network watch zero. (job09/09d; generation ~24.1 t/s trunkmix at C1 placement vs 42.1 t/s stock at champion placement - placement/size effect, not a quality signal.)")
setf(5, "done", "Compare: trunkmix AUTHENTICATED C1/C2/C3 with the grid's highest agreement (0.928, no outlier prompt) but a real PPL cost on C1 (+2.75%) and C3 (+1.67%), near-zero on C2 (-0.19%). Vs pures: it does NOT beat the best pure format on PPL (blk_int8el_b16 / B8-X1 are tighter); it beats every pure on agreement. Vs split-personality (different axis - placement vs function): splitmix was +1.87%/+0.45% at agr 0.717; trunkmix is better on C2 and on agreement everywhere, worse on C1 PPL. Long task: no trunk damage signature. Verdict in the lane record.")
setf(6, "done", "Record complete: record-lane4-trunk-format.md stands alone (inventory, tensor map, build recipe + oomd incidents, grade table, long-task protocol + scores, comparison, reproduction steps). C4 NOT RUN by lane rule (iGPU excluded).")
d["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
json.dump(d, open(PH, "w"), indent=1)
print("closeout flips written:", [(i["name"][:30], i["state"]) for i in d["items"]], flush=True)
print("JOB10 DONE")
