#!/usr/bin/env python3
"""Survey B17 closeout: write TN-EXTENSION.md into ~/hipblaslt-override/
(documenting the two survey-installed TN entries + removal), and flip the
survey tab phases: B done, C+D running."""
import json, os, time
os.nice(10)
HOME = "~"
def out(s=""): print(s, flush=True)
DOC = """# TN extension to the hipBLASLt kernel-pick override — Dec 14, 2026

Installed by the 9070 XT platform headroom survey (Workstream B), per Cory's
standing rule: run our own verified fixes until upstream merges them. Stock
files are untouched; this directory is a side copy selected only when
HIPBLASLT_TENSILE_LIBPATH points here (see apply.sh / remove.sh in
~/tools/hipblaslt-kernel-pick).

## What was added (on top of the Dec 11 NN-table corrections)
File: TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1201.dat
(row 1 Matching table; both keys were ABSENT stock — the stock picks were
heuristic-fallback choices):
- key [1024, 2048, 1, 2048] -> solution 86425
  stock pick 86617; interleaved A/B ratio 1.051 (medians 121.8 vs 115.8 TF);
  FP64-anchor grade 3.484e-04 (FP16 level), identical for both solutions.
- key [512, 4096, 1, 4096] -> solution 86592
  stock pick 86352; interleaved A/B ratio 1.260 (medians 121.2 vs 96.2 TF);
  grade 3.292e-04.

## Scope note (measured, Dec 14)
These keys are hipBLASLt problems in caller orientation. PyTorch's FP16
nn.Linear issues the TRANSPOSED problems (its (2048,1024,2048) and
(4096,512,4096) problems were fully swept the same night: stock defaults
86356 / 87169 are within ~1% of their files' best — healthy, nothing to
fix). These two entries serve any caller that issues the caller-orientation
problems; they do not change torch's audited linears.

## Removal
Unset HIPBLASLT_TENSILE_LIBPATH (or run remove.sh) — the whole override,
Dec 11 entries included, stops applying. To remove ONLY this extension:
restore the pre-extension copy of the file above from
~/survey/b/override-backup-TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1201.dat
Full record: record-b-pytorch-pick-table-audit.md in the survey workspace.
"""
open(f"{HOME}/hipblaslt-override/TN-EXTENSION.md", "w").write(DOC)
out("TN-EXTENSION.md written")
pj = f"{HOME}/joe-link/survey-phases.json"
ph = json.load(open(pj))
ph["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
for it in ph["items"]:
    if it["name"].startswith("B "):
        it["state"] = "done"
        it["note"] = ("VERDICT: torch's transposed table is HEALTHY at the problems torch actually issues - full-file sweeps: (2048,1024,2048) default within 1.0% of best; "
                      "(4096,512,4096) default confirmed by interleaved A/B (an apparent +15% challenger was clock drift, ratio 0.987). "
                      "Two genuine bad picks found + fixed at caller-orientation problems: (1024,2048,2048) +5.1% and (512,4096,4096) +26.0%, graded + A/B-confirmed, "
                      "INSTALLED in ~/hipblaslt-override (TN-EXTENSION.md there); NN control intact.")
    if it["name"].startswith("C"):
        it["state"] = "running"
json.dump(ph, open(pj, "w"), indent=1)
out("phases flipped: B=done, C+D=running")
out("B17 DONE")
