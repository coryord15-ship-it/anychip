#!/usr/bin/env python3
import os, json
p = os.path.expanduser('~/fp8-2000-run-out/why2_w7.json')
res = json.load(open(p))
def get(fmt, lay, m, n, k):
    for r in res:
        if (r['fmt'], r['lay'], r['M'], r['N'], r['K']) == (fmt, lay, m, n, k):
            return r
    return None
for fmt, m, n, k in [('e5m2', 1, 6656, 4096), ('e4m3', 1, 6656, 4096),
                     ('e4m3', 512, 4096, 6656)]:
    tt = get(fmt, 'TT', m, n, k)
    tn = get(fmt, 'TN', m, n, k)
    if not tt or not tn:
        print('MISSING', fmt, m, n, k, flush=True)
        continue
    tset = [c[0] for c in tt['list']]
    nset = [c[0] for c in tn['list']]
    inter = sorted(set(tset) & set(nset))
    print(f"{fmt} {m}x{n}x{k}: TT list {len(tset)} cands, TN list {len(nset)}, "
          f"shared indices {len(inter)}", flush=True)
    print(f"  TT order[:8] {tset[:8]}", flush=True)
    print(f"  TN order[:8] {nset[:8]}", flush=True)
    print(f"  TT-only {sorted(set(tset)-set(nset))}", flush=True)
    print(f"  TN-only {sorted(set(nset)-set(tset))}", flush=True)
    tmap = {idx: ms for _, idx, ms in tt['timed']}
    nmap = {idx: ms for _, idx, ms in tn['timed']}
    common = [i for i in inter if i in tmap and i in nmap]
    if common:
        pairs = [(i, round(tmap[i], 4), round(nmap[i], 4)) for i in common[:10]]
        print(f"  shared timed (idx, TT ms, TN ms): {pairs}", flush=True)
print('DONE', flush=True)
