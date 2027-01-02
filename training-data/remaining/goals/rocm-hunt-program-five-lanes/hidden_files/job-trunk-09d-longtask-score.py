#!/usr/bin/env python3
"""Lane 4 job09d: final long-task scoring on the clean generation body
(text between '[End thinking]' and the final 'ALL PARTS COMPLETE'):
per-part item coverage, words/chars, tail unique-line ratio, 8-gram
repetition rate. Both files scored identically."""
import json, os, re
os.nice(10)
RES = "/mnt/nvme-stage/auth-work/phase2/results"
def out(s=""): print(s, flush=True)
for tag in ["trunkmix", "stock-champion"]:
    o = open(f"{RES}/longtask__{tag}.txt").read()
    body = o[o.rfind("[End thinking]") + len("[End thinking]"):o.rfind("ALL PARTS COMPLETE")]
    parts = {}
    cur = None
    for line in body.splitlines():
        pm = re.match(r"\s*#?\s*Part\s*([1-4])\b", line)
        if pm: cur = int(pm.group(1)); parts.setdefault(cur, [])
        nm = re.match(r"\s*(\d{1,2})\.\s+\S", line)
        if nm and cur: parts[cur].append(int(nm.group(1)))
    cov = {p: {"items": len(v), "max_item": max(v) if v else 0,
               "sequential": v == list(range(1, len(v) + 1))} for p, v in sorted(parts.items())}
    lines = [l.strip() for l in body.splitlines() if l.strip()]
    tail = lines[-40:]
    uniq = len(set(tail)) / max(1, len(tail))
    words = body.split()
    grams = [" ".join(words[i:i+8]) for i in range(max(0, len(words) - 8))]
    rep = 1 - (len(set(grams)) / max(1, len(grams)))
    res = {"tag": tag, "completed": True, "gen_chars": len(body), "gen_words": len(words),
           "coverage": cov, "tail_unique_line_ratio": round(uniq, 3), "rep_8gram_rate": round(rep, 4)}
    out(f"SCORE {tag}: {json.dumps(res)}")
out("JOB09D DONE")
