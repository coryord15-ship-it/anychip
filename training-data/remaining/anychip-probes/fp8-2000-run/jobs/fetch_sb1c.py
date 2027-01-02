#!/usr/bin/env python3
import json, os
R = json.load(open(os.path.expanduser('~/fp8-2000-run-out/state_bench1.json')))
for k in ('curve554', 'singles555', 'ws0_561', 'ws562'):
    print(f'== {k} ==')
    for key, v in R[k].items():
        if isinstance(v, dict):
            print(key, 'pick=', v.get('pick_index'), 'ms=', v.get('pick_ms'), 'per=', v.get('per_gemm_us'), 'err=', v.get('error'))
        else:
            print(key, '=', v)
    print()
for k in ('wssweep558', 'wssweep559'):
    print(f'== {k} ==')
    for key, v in R[k].items():
        print(key, 'pick=', v.get('pick_index'), 'ms=', v.get('pick_ms'))
    print()
h = R['heur']
for key, v in h.items():
    ws = sorted(set(c['workspace'] for c in v.get('candidates', [])))
    print('heur', key, 'ncand=', v.get('n_candidates'), 'ws values=', ws)
