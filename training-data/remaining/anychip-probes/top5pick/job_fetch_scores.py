import json, os, statistics
D=os.path.expanduser("~/top5pick")
scores=json.load(open(os.path.join(D,"scores47.json")))
rec=json.load(open(os.path.join(D,"recorded47.json")))
# recorded candidate order/ms per shape from G1 raw
rows=[json.loads(l) for l in open(os.path.expanduser("~/wave4-results-g1/results.jsonl"))]
p46=[r for r in rows if r.get('phase')=='p46']
tool={}
for l in open(os.path.join(D,"validation.jsonl")):
    try: r=json.loads(l[l.index('{'):])
    except Exception: continue
    if r.get('mode')=='top5pick' and 'best_ms' in r:
        tool.setdefault((r['dtype'],r['layout'],r['M'],r['N'],r['K']),[]).append(r)
used={}
npass=sum(1 for s in scores if s['pass'])
print(f"SCORE within5pct={npass}/47  correctness_failures={sum(1 for s in scores if s.get('tool_pick_correct') is False or s.get('tool_chosen_correct') is False)}", flush=True)
drifts=[]
for s,r46 in zip(scores,p46):
    key=(s['dtype'],s['layout'],s['M'],s['N'],s['K'])
    lst=tool.get(key,[]); i=used.get(key,0); used[key]=i+1
    t=lst[i] if i<len(lst) else {}
    cand={c['index']:c['ms'] for c in r46['candidates']}
    order=[c['index'] for c in r46['candidates']]
    tb=s['true_best_index']
    rank_rec = order.index(tb) if tb in order else -1
    timed_idx=[c['index'] for c in t.get('candidates',[])]
    in5 = tb in timed_idx
    # drift: tool ms / recorded ms for the pick index (present in both runs)
    pk=s['pick_index']
    drift = (t.get('pick_ms')/cand[pk]) if pk in cand and t.get('pick_ms') else -1
    if drift>0: drifts.append(drift)
    if not s['pass']:
        print(f"FAIL {s['dtype']} {s['layout']} {s['M']}x{s['N']}x{s['K']} ratio={s['ratio_vs_recorded_best']:.3f} "
              f"rec_best_idx={tb} rec_rank={rank_rec} in_tool_top5={in5} tool_chosen={s.get('tool_chosen_index')} "
              f"tool_best_ms={s.get('tool_best_ms')} rec_best_ms={s['true_best_ms']} pick_drift={drift:.3f}", flush=True)
print(f"PICK_DRIFT median={statistics.median(drifts):.3f} min={min(drifts):.3f} max={max(drifts):.3f} n={len(drifts)}", flush=True)
print("FETCH_DONE", flush=True)
