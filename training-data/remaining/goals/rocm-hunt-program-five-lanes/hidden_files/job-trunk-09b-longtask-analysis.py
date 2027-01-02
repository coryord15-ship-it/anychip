#!/usr/bin/env python3
"""Lane 4 job09b: proper structural scoring of the saved long-task outputs.
job09's inline parser missed the token counts (this build prints a
different timings format) and mis-attributed item numbers. This job reads
phase2/results/longtask__{trunkmix,stock-champion}.txt and reports:
llama_perf eval/prompt token counts, generation word count, per-part
numbered-item coverage (max item + item count per part), completion,
and the first/last generation lines for a coherence read."""
import json, os, re
os.nice(10)
RES = "/mnt/nvme-stage/auth-work/phase2/results"
def out(s=""): print(s, flush=True)
for tag in ["trunkmix", "stock-champion"]:
    o = open(f"{RES}/longtask__{tag}.txt").read()
    m = re.search(r"eval time =\s*([0-9.]+) ms /\s*(\d+) tokens", o)
    n_eval = int(m.group(2)) if m else None
    ev_tps = (n_eval / (float(m.group(1)) / 1000.0)) if m else None
    m2 = re.search(r"prompt eval time =\s*([0-9.]+) ms /\s*(\d+) tokens", o)
    n_prompt = int(m2.group(2)) if m2 else None
    # generation body: after the prompt echo's last task line, before the stats footer
    body = o
    if "ALL PARTS COMPLETE" in body:
        body = body.split("ALL PARTS COMPLETE")[0]
    if "principles of clear technical writing" in body:
        body = body.split("principles of clear technical writing", 1)[-1]
        body = body.split("\n", 1)[-1] if "\n" in body else body
    parts = {}
    cur = None
    for line in body.splitlines():
        pm = re.search(r"Part\s*([1-4])\b", line)
        if pm and ("Part" in line[:12] or line.strip().startswith(("Part", "#"))):
            cur = int(pm.group(1)); parts.setdefault(cur, [])
        nm = re.match(r"\s*(?:[-*]\s*)?(\d{1,2})[.)]\s+\S", line)
        if nm and cur:
            parts.setdefault(cur, []).append(int(nm.group(1)))
    cov = {p: {"count": len(v), "max": max(v) if v else 0} for p, v in sorted(parts.items())}
    words = len(body.split())
    res = {"tag": tag, "n_prompt_tokens": n_prompt, "n_eval_tokens": n_eval,
           "eval_tps": round(ev_tps, 2) if ev_tps else None,
           "completed": "ALL PARTS COMPLETE" in o, "gen_words": words, "coverage": cov}
    out(f"ANALYSIS {tag}: {json.dumps(res)}")
    glines = [l for l in body.splitlines() if l.strip()]
    out(f"ANALYSIS {tag} FIRST GEN LINES: " + " | ".join(glines[:3])[:400])
    out(f"ANALYSIS {tag} LAST GEN LINES: " + " | ".join(glines[-3:])[:400])
out("JOB09B DONE")
