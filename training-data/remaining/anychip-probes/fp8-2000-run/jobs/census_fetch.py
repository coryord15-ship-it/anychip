#!/usr/bin/env python3
import json, os
p = os.path.expanduser('~/fp8-2000-run-out/model_census.jsonl')
rows = [json.loads(l) for l in open(p)]
print('total rows:', len(rows), flush=True)
lm = [r for r in rows if 'language_model' in r['name']]
vis = [r for r in rows if 'vision' in r['name']]
print('language_model tensors:', len(lm), 'vision:', len(vis), flush=True)
import collections
kinds = collections.Counter()
for r in lm:
    parts = r['name'].split('.')
    kinds[parts[-2] if len(parts) >= 2 else r['name']] += 1
print('kinds:', dict(kinds), flush=True)
layers = sorted({int(r['name'].split('layers.')[1].split('.')[0]) for r in lm if 'layers.' in r['name']})
print('layers covered:', layers[:5], '...', layers[-3:] if len(layers) > 3 else '', 'count', len(layers), flush=True)
emb = [r for r in rows if 'embed' in r['name']]
for r in emb: print('EMB', r['name'], r['shape'], round(r['e4m3'], 4), flush=True)
print('DONE', flush=True)
