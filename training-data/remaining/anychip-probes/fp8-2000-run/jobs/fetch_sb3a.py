#!/usr/bin/env python3
import json, os
R = json.load(open(os.path.expanduser('~/fp8-2000-run-out/state_torch3a.json')))
for k in ('s574', 's575', 's580', 's576', 's577', 's578', 's590', 's592', 's595', 's601'):
    print(f'== {k} =='); print(json.dumps(R.get(k))[:1500]); print()
print('== s609 ==')
print('torch series', R['s609']['torch_series'])
print('triton series', R['s609']['triton_series'])
print('== s610 smi ==')
for s in R['s610']['rocm_smi_samples']: print(s[:280])
