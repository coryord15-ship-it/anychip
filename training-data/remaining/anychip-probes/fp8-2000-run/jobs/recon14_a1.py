#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""Qwen4 capture stats: named classes only (skip node_N flood), layer-24 names."""
import json, re, time
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:7.1f}s] {m}', flush=True)
OUT = os.path.expanduser('~/fp8-2000-run-out')
txt = open(f'{OUT}/act_qwen4.stats.json').read()
txt = re.sub(r':\s*-inf\b', ': -1e30', txt); txt = re.sub(r':\s*inf\b', ': 1e30', txt)
txt = re.sub(r':\s*nan\b', ': 0', txt)
st = json.loads(txt)
def base(name): return re.sub(r'-\d+$', '-L', name)
classes = {}
nnode = 0
for name, s in st.items():
    if re.match(r'node_\d+', name):
        nnode += 1; continue
    b = base(name)
    c = classes.setdefault(b, {'n': 0, 'total': 0, 'ne': s['ne'], 'zeros': 0, 'max': 0.0, 'min': 0.0})
    c['n'] += 1; c['total'] += s['total']; c['zeros'] += s['zeros']
    c['max'] = max(c['max'], s['max']); c['min'] = min(c['min'], s['min'])
hb(f'qwen4: {len(st)} entries, {nnode} node_N unnamed, {len(classes)} named classes')
for b in sorted(classes):
    c = classes[b]
    print(f"{b:34s} x{c['n']:4d} ne={c['ne']} tot={c['total']:>13,} z={c['zeros']:,} range=[{c['min']:.4g},{c['max']:.4g}]", flush=True)
print('layer-24 names:', [n for n in st if n.endswith('-24')], flush=True)
print('layer-0 names:', [n for n in st if n.endswith('-0')][:40], flush=True)
hb('DONE')
