CONFIG = __CFG__  # fill_submit placeholder (unused)
import json, os, re, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
OUT = r"D:\our-exl3\doors\grade-door3"
pat = re.compile(r"(prompt eval|eval) time =\s*([\d.]+) ms /\s*(\d+) tokens \(.*?([\d.]+) tokens per second\)")
for label in ["door3-shadow", "q4km"]:
    p = os.path.join(OUT, f"server-{label}.log")
    if not os.path.exists(p):
        print(f"RESULT {json.dumps({'label': label, 'missing': True})}", flush=True); continue
    pe_tok = pe_ms = ev_tok = ev_ms = 0.0
    n_pe = n_ev = 0
    for line in open(p, encoding="utf-8", errors="replace"):
        m = pat.search(line)
        if not m: continue
        ms, ntok = float(m.group(2)), int(m.group(3))
        if m.group(1) == "prompt eval": pe_ms += ms; pe_tok += ntok; n_pe += 1
        else: ev_ms += ms; ev_tok += ntok; n_ev += 1
    print("RESULT " + json.dumps({"label": label,
        "prompt_reqs": n_pe, "prompt_tok": int(pe_tok),
        "prompt_tps": round(pe_tok / (pe_ms / 1000.0), 1) if pe_ms else None,
        "eval_reqs": n_ev, "eval_tok": int(ev_tok),
        "eval_tps": round(ev_tok / (ev_ms / 1000.0), 1) if ev_ms else None}), flush=True)
print("=== TIMING PULL DONE (status=done) ===", flush=True)
