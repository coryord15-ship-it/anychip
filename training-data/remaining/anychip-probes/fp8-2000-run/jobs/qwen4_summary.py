#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 9: aggregates over qwen4_census.jsonl for MODEL
#1451/#1452/#1476/#1477. Damage model as in census2_summary."""
import json, re
import numpy as np
P = os.path.expanduser('~/fp8-2000-run-out/qwen4_census.jsonl')
rows = [json.loads(l) for l in open(P) if '"e4m3"' in l]
print('rows', len(rows), flush=True)
def layer_of(name):
    m = re.search(r'blk\.(\d+)\.', name)
    return int(m.group(1)) if m else -1
def kind_of(name):
    if 'ffn_moe' in name or 'exp' in name: return 'moe'
    if 'attn' in name: return 'attn'
    if 'ffn' in name: return 'ffn_dense'
    if 'token_embd' in name: return 'embed'
    if 'output' in name: return 'head'
    return 'other'
for r in rows:
    r['layer'] = layer_of(r['name']); r['kind'] = kind_of(r['name'])
    r['shape'] = [int(x) for x in r['shape']]
    r['numel'] = int(np.prod(r['shape'])); r['e2'] = r['e4m3']**2 * r['numel']
def pooled(rs):
    den = sum(r['numel'] for r in rs)
    return round(float(np.sqrt(sum(r['e2'] for r in rs)/max(den, 1))), 5) if den else None
L = sorted({r['layer'] for r in rows if r['layer'] >= 0})
out = {'n_tensors': len(rows), 'n_layers': len(L)}
out['layer_damage'] = [pooled([r for r in rows if r['layer'] == l]) for l in L]
out['pooled_all'] = pooled(rows)
out['pooled_e5m2'] = round(float(np.sqrt(sum(r['e5m2']**2 * r['numel'] for r in rows)/sum(r['numel'] for r in rows))), 5)
out['pooled_b32'] = round(float(np.sqrt(sum(r['e4m3_b32']**2 * r['numel'] for r in rows)/sum(r['numel'] for r in rows))), 5)
for k in ('moe', 'attn', 'ffn_dense', 'embed', 'head', 'other'):
    rs = [r for r in rows if r['kind'] == k]
    if rs: out[f'kind_{k}'] = {'damage': pooled(rs), 'numel_B': round(sum(r['numel'] for r in rs)/1e9, 2), 'n': len(rs)}
e = np.array([r['e4m3'] for r in rows])
out['tensor_e4m3_quantiles'] = [round(float(x), 5) for x in np.quantile(e, [0, .25, .5, .75, 1])]
print('RESULT ' + json.dumps(out), flush=True)
print('DONE', flush=True)
