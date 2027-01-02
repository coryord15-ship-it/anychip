import json, os
P = os.path.expanduser("~/fp8-hammer/results/f8_wsflip.jsonl")
rows = [json.loads(ln) for ln in open(P)]
print(f"wsflip cells: {len(rows)}", flush=True)
errs = [r for r in rows if "error" in r]
print(f"error cells: {len(errs)}", flush=True)
for r in errs[:6]: print("  ERR", r.get("fmt"), r.get("layout"), r.get("M"), r.get("N"), r.get("K"), r["error"], flush=True)
ok = [r for r in rows if "error" not in r]
flips = [r for r in ok if r.get("flip")]
print(f"pick flips ws0->ws32: {len(flips)}/{len(ok)}", flush=True)
for r in flips:
    print(f"  FLIP {r['fmt']} {r['layout']} {r['M']}x{r['N']}x{r['K']}: idx {r['pick_ws0']}->{r['pick_ws32']}, ms {r['ms_ws0']:.4f} vs {r['ms_ws32']:.4f} (rc {r['rc_ws0']}/{r['rc_ws32']})", flush=True)
# cost of being stuck with the ws=0 pick's kernel at ws32 timing isn't directly measured;
# report ms ratio where both timed
both = [r for r in ok if r.get("ms_ws0", -1) > 0 and r.get("ms_ws32", -1) > 0]
bad_time = [r for r in ok if r.get("rc_ws0") != 0 or r.get("rc_ws32") != 0]
print(f"cells with a failed timing run: {len(bad_time)}", flush=True)
for r in bad_time[:8]:
    print(f"  TIMEFAIL {r['fmt']} {r['layout']} {r['M']}x{r['N']}x{r['K']}: rc {r['rc_ws0']}/{r['rc_ws32']} ms {r['ms_ws0']} / {r['ms_ws32']}", flush=True)
print("ANALYZE WSFLIP DONE", flush=True)
