#!/usr/bin/env python3
import json, os, subprocess
R = json.load(open(os.path.expanduser('~/fp8-2000-run-out/env_thermal2.json')))
def med(v):
    v = sorted(v); return v[len(v)//2] if v else None
for arm in ('soak_e4m3', 'soak_bf16'):
    v = R[arm]; s = v['samples']; c = v['counts']
    pw = [x['power_w'] for x in s if 'power_w' in x]
    sc = [x['sclk_mhz'] for x in s if 'sclk_mhz' in x]
    jn = [x['junction_c'] for x in s if 'junction_c' in x]
    mc = sorted(set(x['mclk_mhz'] for x in s if 'mclk_mhz' in x))
    # throughput per interval from counts
    rates = []
    for i in range(1, len(s)):
        dt = s[i]['t'] - s[i-1]['t']
        if dt > 0: rates.append((c[i] - c[i-1]) / dt)
    print(f'== {arm} == total_calls={v["total_calls"]} samples={len(s)}')
    print(f'  power W: first={pw[0]} median={med(pw)} max={max(pw)} last5={pw[-5:]}')
    print(f'  sclk MHz: min={min(sc)} median={med(sc)} max={max(sc)} frac_at_max={sum(1 for x in sc if x == max(sc))/len(sc):.2f}')
    print(f'  junction C: first={jn[0]} max={max(jn)} last5={jn[-5:]}')
    print(f'  mclk values: {mc}')
    print(f'  rate/s: first5={rates[:5]} last5={rates[-5:]}')
    print(f'  samples[0..2]: {s[:2]}')
txt = subprocess.run(['rocm-smi', '--showrasinfo'], capture_output=True, text=True, timeout=30).stdout
import re
sec = txt.split('GPU[0]')[-1]
rows = [x.strip()[:110] for x in sec.splitlines() if re.search(r'\b\d+\b', x) and ('Enabled' in x or 'Disabled' in x or 'Error' in x)]
print('RAS GPU0 rows sample:', rows[:14])
