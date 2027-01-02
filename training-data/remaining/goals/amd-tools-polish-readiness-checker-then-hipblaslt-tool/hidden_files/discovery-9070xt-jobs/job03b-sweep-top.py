#!/usr/bin/env python3
"""Discovery 9070XT - job 3b: print the top of the sweep table from
sweep_results.json (the job03 stdout tail cut it off), at full
precision for the suspicious near-identical rows."""
import json, os, subprocess, sys, time
try:
    import numpy as np
except ImportError:
    if os.environ.get("DISCOVERY_REEXEC") != "1":
        os.environ["DISCOVERY_REEXEC"] = "1"
        os.execv("/usr/bin/python3", ["/usr/bin/python3", os.path.abspath(__file__)])
    raise

def hb(msg):
    print(f"[hb {time.strftime('%H:%M:%S')}] {msg}", flush=True)

d = json.load(open("~/discovery-9070xt/sweep_results.json"))
rows = d["rows"]
by_rank = sorted(rows, key=lambda r: (r["rank"] is None, r["rank"]))
print("== TOP 40 by pooled rank ==", flush=True)
for r in by_rank[:40]:
    tag = f" HOUSE:{r['house']}" if r["house"] else ""
    print(f"{r['rank']:>3} {r['name']:<28} {r['source']:<9} bpv={r['bpv']:>6.3f} "
          f"rel={r['rel_rms']:.6e} med={r['med_rel_rms']:.3e} worst={r['worst_rel_rms']:.3e} "
          f"ovf={r['ovf']} {'PARETO' if r['pareto'] else ''}{tag}", flush=True)
print("== house + incumbent rows ==", flush=True)
for r in by_rank:
    if r["house"] or r["source"] == "registry":
        print(f"{r['rank']:>3} {r['name']:<28} {r['source']:<9} bpv={r['bpv']:>6.3f} "
              f"rel={r['rel_rms']:.6e} med={r['med_rel_rms']:.3e} {'PARETO' if r['pareto'] else ''} "
              f"{'HOUSE:' + r['house'] if r['house'] else ''}", flush=True)
print("== full-precision spot check ==", flush=True)
for nm in ("f4_e1m2", "f4_e2m1", "f5_e3m1", "f6_e2m3", "blk_f8_e3m4_b32_fp16",
           "blk_f8_e4m3p_b32_fp16", "blk_int8el_b32_fp16", "blk_int4el_b16_fp16",
           "mxfp4", "mxint8", "fp8_e4m3", "fp16", "bf16"):
    r = next((x for x in rows if x["name"] == nm), None)
    if r:
        print(f"{nm:<28} rel_rms={r['rel_rms']!r} med={r['med_rel_rms']!r}", flush=True)
print("== best per bit-class (pooled) ==", flush=True)
for lo, hi in ((0, 4.6), (4.6, 5.6), (5.6, 6.6), (6.6, 8.6), (8.6, 9.1), (9.1, 17)):
    pool = [r for r in rows if lo < r["bpv"] <= hi and r["rel_rms"] is not None]
    pool.sort(key=lambda r: r["rel_rms"])
    for r in pool[:3]:
        print(f"class ({lo},{hi}] {r['name']:<28} bpv={r['bpv']:.3f} rel={r['rel_rms']:.4e} "
              f"med={r['med_rel_rms']:.3e}", flush=True)
hb("JOB3B DONE")
