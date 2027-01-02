#!/usr/bin/env python3
import os, json
p = os.path.expanduser('~/fp8-2000-run-out/why2_w4.json')
recs = json.load(open(p))
for tag in ('below', 'at', 'at_ws0', 'b65536'):
    lst = next((r for r in recs if r.get('_tag') == tag and 'list' in r), None)
    cands = [r for r in recs if r.get('_tag') == tag and 'cand' in r]
    ref = next((r for r in recs if r.get('_tag') == tag and 'pick_refcheck' in r), None)
    if not lst:
        print(tag, 'MISSING', flush=True)
        continue
    idxs = [c[0] for c in lst['list']]
    pos = idxs.index(13861) if 13861 in idxs else -1
    t61 = next((c for c in cands if c['idx'] == 13861), None)
    t94 = next((c for c in cands if c['idx'] == 13894), None)
    print(f"{tag}: B={lst['B']} 13861 rank_in_list={pos} "
          f"timed={t61['us_per_gemm'] if t61 else None} us/gemm | "
          f"13894 timed={t94['us_per_gemm'] if t94 else None} us/gemm | "
          f"refcheck={ref}", flush=True)
print('DONE', flush=True)
