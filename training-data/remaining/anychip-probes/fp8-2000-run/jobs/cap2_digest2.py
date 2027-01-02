#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""Digest 2 for #153: per-step amax drift from the series files (loose name
matching) + pooled cache_k/cache_v window rows from cap2_analysis.json."""
import json, re
import numpy as np
OUT = os.path.expanduser('~/fp8-2000-run-out')

for tag, sfn in (('qwen4', 'act2_qwen4.series.json'), ('glimmer_base', 'act2_glimmer_base.series.json')):
    S = json.load(open(f'{OUT}/{sfn}'))
    print(f'--- {tag}: {len(S)} series tensors; sample names:', list(S)[:3])
    fams = {}
    for nm, sd in S.items():
        base = re.sub(r'\s*\((view|permuted|reshaped|transposed)\)\s*$', '', nm)
        fam = re.sub(r'_\d+$', '', re.sub(r'-?\d+$', '', base)) if False else None
        m = re.match(r'^(cache_[a-z]+)_(?:l)?\d+$', base)
        key = m.group(1) if m else base.split('-')[0]
        a = np.array(sd['amax'], dtype=np.float64)
        if len(a) < 32 or a[0] <= 0:
            continue
        fams.setdefault(key, []).append(a.max() / a[0])
    for k, gs in sorted(fams.items()):
        if len(gs) >= 3:
            print(f'{tag} fam {k}: n={len(gs)} amax growth max/start: median={np.median(gs):.3f} p95={np.percentile(gs, 95):.3f} max={np.max(gs):.3f}')

R = json.load(open(f'{OUT}/cap2_analysis.json'))
for tag, d in R['153'].items():
    for g in ('cache_k', 'cache_v'):
        if g in d and d[g].get('windows'):
            print(f"{tag} {g}:", [(w['w'], w['amax'], w['err_fresh'], w['err_fixed'], w['ratio']) for w in d[g]['windows'] if w],
                  'breach:', d[g]['breach_window_1.25x'])
    # earliest breach among standard cache_k_l*/cache_v_l* groups
    eb = [(g, v['breach_window_1.25x']) for g, v in d.items()
          if re.match(r'^cache_[kv]_l\d+$', g) and v.get('breach_window_1.25x') is not None]
    if eb:
        print(f'{tag}: standard KV groups breaching: {len(eb)}, earliest window {min(w for _, w in eb)}')
print('DIGEST2 DONE')
