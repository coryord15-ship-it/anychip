#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""Summarise capture stats: distinct tensor classes per model, shapes, totals.
Also check for attention-probability tensors and full-save name candidates."""
import json, re, time
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:7.1f}s] {m}', flush=True)
OUT = os.path.expanduser('~/fp8-2000-run-out')

def base(name):
    return re.sub(r'-\d+$', '-L', name)

for model in ['qwen4', 'glimmer']:
    hb(f'== {model} ==')
    txt = open(f'{OUT}/act_{model}.stats.json').read()
    txt = re.sub(r':\s*-inf\b', ': -1e30', txt); txt = re.sub(r':\s*inf\b', ': 1e30', txt)
    txt = re.sub(r':\s*nan\b', ': 0', txt)
    st = json.loads(txt)
    classes = {}
    for name, s in st.items():
        b = base(name)
        c = classes.setdefault(b, {'n': 0, 'total': 0, 'finite': 0, 'ne': s['ne'], 'type': s['type'],
                                   'zeros': 0, 'nans': 0, 'infs': 0, 'max': 0.0, 'min': 0.0, 'skip': 0})
        c['n'] += 1; c['total'] += s['total']; c['finite'] += s['finite']
        c['zeros'] += s['zeros']; c['nans'] += s['nans']; c['infs'] += s['infs']; c['skip'] += s['walk_skip']
        c['max'] = max(c['max'], s['max']); c['min'] = min(c['min'], s['min'])
    for b in sorted(classes):
        c = classes[b]
        print(f"{b:34s} x{c['n']:4d} ne={c['ne']} {c['type']:5s} tot={c['total']:>13,} fin={c['finite']:>13,} "
              f"z={c['zeros']:,} nan={c['nans']} inf={c['infs']} skip={c['skip']} range=[{c['min']:.4g},{c['max']:.4g}]", flush=True)
    probs = [n for n in st if re.search(r'soft|prob|kq', n, re.I)]
    print('prob-ish tensors:', probs[:6], '...' if len(probs) > 6 else '', f'({len(probs)})', flush=True)
    n24 = [n for n in st if n.endswith('-24')]
    print('layer-24 names:', n24, flush=True)
hb('DONE')
