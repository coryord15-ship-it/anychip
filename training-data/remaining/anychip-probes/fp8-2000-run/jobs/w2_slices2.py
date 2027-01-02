import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
import json, math
import numpy as np
R = json.load(open(os.path.expanduser('~/fp8-2000-run-out/weights_stats.json')))
def mag_table(ebits, mbits, bias, specials):
    emax = (1 << ebits) - 1; vals = []
    for c in range(128):
        e = (c >> mbits) & emax; m = c & ((1 << mbits) - 1)
        if e == emax:
            if specials == 'ieee': continue
            if m == (1 << mbits) - 1: continue
            vals.append((1.0 + m / (1 << mbits)) * 2.0 ** (e - bias))
        elif e == 0: vals.append((m / (1 << mbits)) * 2.0 ** (1 - bias))
        else: vals.append((1.0 + m / (1 << mbits)) * 2.0 ** (e - bias))
    return np.array(vals)
TAB = {'e4m3fn': mag_table(4, 3, 7, 'fn'), 'e4m3std': mag_table(4, 3, 7, 'ieee'), 'e5m2': mag_table(5, 2, 15, 'ieee')}
for model in ['glimmer', 'qwen4']:
    G = R[model]['classes']['GLOBAL']
    lh = np.array(G['log_hist'], dtype=np.float64)
    edges = -40.0 + (np.arange(lh.size) + 1) / 32.0
    cdf = np.cumsum(lh) / G['n']
    dec = {}
    for q in [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]:
        i = int(np.searchsorted(cdf, q)); dec[str(q)] = float(-40.0 + (i + 0.5) / 32.0)
    print(model, 'log2_deciles', dec)
    print(model, 'mass_below_1', float(lh[edges <= 0].sum() / G['n']))
    for vn, tab in TAB.items():
        print(model, vn, 'codes_below_1_share', float((tab < 1).sum() / (2 * len(tab))),
              'codes_above_maxw_share', float((tab > G['max_abs']).sum() / (2 * len(tab))))
    lo, hi = 2.0 ** dec['0.05'], 2.0 ** dec['0.95']
    tab = TAB['e4m3fn']
    print(model, 'codes_middle90_e4m3fn', float(((tab >= lo) & (tab <= hi)).sum() / len(tab)))
    for vn, sn in [('e4m3fn', 2.0**-6), ('e5m2', 2.0**-14)]:
        print(model, vn, 'subn_out_share', G['var'][vn]['subn_out'] / G['n'],
              'input_mass_below_smallest_normal', float(lh[edges <= math.log2(sn)].sum() / G['n']))
    va = G['var']['e4m3fn']
    print(model, 'ftz relrms', math.sqrt(va['sumsq_ftz'] / G['sum_x2']), 'base', math.sqrt(va['sumsq'] / G['sum_x2']))
print('SLICES2 DONE', flush=True)
