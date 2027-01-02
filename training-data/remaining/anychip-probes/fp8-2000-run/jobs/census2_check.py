import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
import json, os
import numpy as np
P = os.path.expanduser('~/fp8-2000-run-out/model_census2.jsonl')
rows = [json.loads(l) for l in open(P)]
e = np.array([r['e4m3'] for r in rows]); e5 = np.array([r['e5m2'] for r in rows])
for nm, a in (('e4m3', e), ('e5m2', e5)):
    q = np.quantile(a, [0, 0.01, 0.25, 0.5, 0.75, 0.99, 1])
    print(nm, 'quantiles', [round(float(x), 6) for x in q], 'std', round(float(a.std()), 6), flush=True)
srt = sorted(rows, key=lambda r: r['e4m3'])
print('SMALLEST', [(r['name'][-45:], round(r['e4m3'], 5)) for r in srt[:5]], flush=True)
print('LARGEST', [(r['name'][-45:], round(r['e4m3'], 5)) for r in srt[-5:]], flush=True)
print('amax/p999 quantiles', [round(float(x), 2) for x in np.quantile([r['amax_over_p999'] for r in rows], [0, .5, 1])], flush=True)
print('row_sample present:', sum(1 for r in rows if r.get('row_e4m3_sample')), flush=True)
print('DONE', flush=True)
