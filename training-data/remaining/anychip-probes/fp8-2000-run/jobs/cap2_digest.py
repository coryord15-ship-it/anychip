#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""Digest of cap2_analysis.json: prints the verdict-grade numbers (<8 KB)."""
import json, re
import numpy as np
OUT = os.path.expanduser('~/fp8-2000-run-out')
R = json.load(open(f'{OUT}/cap2_analysis.json'))

print('=== 152 ===')
for tag, d in R['152'].items():
    agg = d['aggregate']
    print(f"{tag} aggregate: neededP={agg.get('neededP')} neededD={agg.get('neededD')} "
          f"P_tensor={agg['P']['tensor'][0]} P_b16={agg['P']['b16'][0]} D_tensor={agg['D']['tensor'][0]} D_b16={agg['D']['b16'][0]}")
    diff = {g: (v['neededP'], v['neededD']) for g, v in d['classes'].items() if v['neededP'] != v['neededD']}
    print(f"{tag}: {len(d['classes'])} classes, {len(diff)} with phase-differing need: {diff}")
    from collections import Counter
    print(f"{tag} neededP dist: {Counter(v['neededP'] for v in d['classes'].values())}; "
          f"neededD dist: {Counter(v['neededD'] for v in d['classes'].values())}")

print('=== 153 ===')
for tag, d in R['153'].items():
    cache_rows = {g: v for g, v in d.items() if g.startswith('cache_')}
    pooled = d.get('cache_k', {}), d.get('cache_v', {})
    breaches = {g: v['breach_window_1.25x'] for g, v in cache_rows.items()}
    print(f"{tag}: cache groups={len(cache_rows)} breaches={ {k: v for k, v in list(breaches.items())[:6]} } ...")
    nb = sum(1 for v in breaches.values() if v is not None)
    print(f"{tag}: cache groups breaching 1.25x: {nb}/{len(breaches)}; series={d.get('_series_cache_summary')}")
    other = {g: v['breach_window_1.25x'] for g, v in d.items()
             if not g.startswith('cache_') and not g.startswith('_') and v.get('breach_window_1.25x') is not None}
    print(f"{tag}: non-cache breachers: {other}")
    for g in ('cache_k', 'cache_v'):
        if g in d and d[g].get('windows'):
            print(f"{tag} {g} windows:", [(w['w'], w['amax'], w['err_fresh'], w['err_fixed'], w['ratio']) for w in d[g]['windows'] if w])

print('=== 235 ===')
for tag, per in R['235'].items():
    ratios = np.array([v['ratio'] for v in per.values() if v['ratio'] is not None])
    worst = max(per.items(), key=lambda kv: kv[1]['ratio'] or 0)
    print(f"{tag}: classes={len(per)} ratio median={np.median(ratios):.4f} p95={np.percentile(ratios, 95):.4f} "
          f"max={ratios.max():.4f} worst={worst[0]} {worst[1]}")

print('=== 234 ===')
d = R['234']
if d:
    per = d['classes']
    ar = np.array([v['amax_ratio'] for v in per.values() if v['amax_ratio']])
    hurt = {g: round(v['code_err_mixed_scale'] / v['code_err_own'], 3) for g, v in per.items() if v['code_err_own'] > 0}
    worst = max(hurt.items(), key=lambda kv: kv[1])
    print(f"classes={len(per)} amax_ratio code/mixed: median={np.median(ar):.3f} min={ar.min():.3f} max={ar.max():.3f}")
    print(f"code err inflation under mixed scale: median={np.median(list(hurt.values())):.3f} worst={worst}")
    lay = d['norm_layer_amax_ratio_code_over_mixed']
    lv = np.array(list(lay.values()))
    print(f"norm layers={len(lay)} amax ratio: min={lv.min():.3f} median={np.median(lv):.3f} max={lv.max():.3f}")

print('=== 236 ===')
d = R['236']
for pair, rows in d['pairs'].items():
    ok = {g: v for g, v in rows.items() if v['err_own'] > 0 and g}
    if not ok:
        print(f"{pair}: only degenerate rows")
        continue
    worst = max(ok.items(), key=lambda kv: kv[1]['ratio'] or 0)
    med = np.median([v['ratio'] for v in ok.values() if v['ratio'] is not None])
    print(f"{pair}: classes={len(ok)} median ratio={med:.3f} worst={worst[0]} {worst[1]}")
# identify the '' group: scan stats keys
S = json.load(open(f'{OUT}/act2_qwen4.stats.json'))
def group_key(base_name):
    m = re.match(r'^cache_([kv])_l\d+$', base_name)
    if m:
        return 'cache_' + m.group(1)
    n = base_name
    n = re.sub(r'\s*\((view|permuted|reshaped|transposed)\)\s*$', '', n)
    m = re.match(r'^(.*)-(\d+)$', n)
    return m.group(1) if m else n
empty = [k for k in S if '|' in k and group_key(k.rsplit('|', 1)[0]) == '']
print('empty-group raw names (first 10):', empty[:10])
print('DIGEST DONE')
