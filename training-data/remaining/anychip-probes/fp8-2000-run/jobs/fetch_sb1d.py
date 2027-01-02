#!/usr/bin/env python3
import json, os
R = json.load(open(os.path.expanduser('~/fp8-2000-run-out/state_bench1.json')))
print('== curve554 small B ==')
for k, v in R['curve554'].items():
    print(k, 'pick=', v.get('pick_index'), 'per=', v.get('per_gemm_us'))
print('== batch553 remaining ==')
for k, v in R['batch553'].items():
    if '(512' in k or '(1024' in k or '(2048' in k or 'B100000' in k:
        print(k, 'pick=', v.get('pick_index'), 'per=', v.get('per_gemm_us'), 'ms=', v.get('batch_ms'))
