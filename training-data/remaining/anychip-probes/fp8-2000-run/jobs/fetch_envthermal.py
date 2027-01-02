#!/usr/bin/env python3
import json, os
p = os.path.expanduser('~/fp8-2000-run-out/env_thermal.json')
if os.path.exists(p):
    R = json.load(open(p))
    print('keys:', list(R.keys()))
    for k in ('pre', 'probe_after_fp8_soak_ms', 'probe_after_bf16_soak_ms', 'post'):
        if k in R: print(f'== {k} =='); print(str(R[k])[:900]); print()
    for k in ('soak_e4m3', 'soak_e5m2', 'soak_bf16'):
        if k in R:
            v = R[k]
            s = v.get('samples', [])
            print(f'== {k} == calls={v.get("total_calls")} samples={len(s)} picks={v.get("picks")}')
            if s:
                print('first:', s[0]); print('mid:', s[len(s)//2]); print('last:', s[-1])
            print('err_ramp:', v.get('err_ramp'), 'err_end:', v.get('err_end'))
            print()
else:
    print('env_thermal.json MISSING')
