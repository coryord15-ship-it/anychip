#!/usr/bin/env python3
import json, os
p = os.path.expanduser('~/fp8-2000-run-out/model_census.jsonl')
rows = [json.loads(l) for l in open(p)]
print('rows:', len(rows), flush=True)
for r in rows:
    if 'layers.10.' in r['name'] or 'layers.0.' in r['name']:
        print(r['name'].split('language_model.')[-1], r['shape'], 'e4m3', round(r['e4m3'], 4), 'e5m2', round(r['e5m2'], 4), 'amax/p999', round(r['amax_over_p999'], 2), flush=True)
print('DONE', flush=True)
