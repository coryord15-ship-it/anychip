#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 campaign W2: turn weights_stats.json into verdict-ready aggregates
for the FMT B-tensor weight ideas. Prints one JSON digest."""
import json, math
import numpy as np

P = os.path.expanduser('~/fp8-2000-run-out/weights_stats.json')
R = json.load(open(P))
OUT = {}

def relrms(acc, vn):
    va = acc['var'][vn]
    return math.sqrt(va['sumsq'] / acc['sum_x2']) if acc['sum_x2'] else 0.0
def rate(acc, vn, key):
    return acc['var'][vn][key] / acc['n'] if acc['n'] else 0.0

# format magnitude tables (positive finite values, ascending)
def mag_table(ebits, mbits, bias, specials):
    emax = (1 << ebits) - 1
    vals = []
    for c in range(128):
        e = (c >> mbits) & emax; m = c & ((1 << mbits) - 1)
        if e == emax:
            if specials == 'ieee': continue
            if m == (1 << mbits) - 1: continue
            vals.append((1.0 + m / (1 << mbits)) * 2.0 ** (e - bias))
        elif e == 0: vals.append((m / (1 << mbits)) * 2.0 ** (1 - bias))
        else: vals.append((1.0 + m / (1 << mbits)) * 2.0 ** (e - bias))
    return np.array(vals)
TAB = {'e4m3fn': mag_table(4, 3, 7, 'fn'), 'e4m3std': mag_table(4, 3, 7, 'ieee'),
       'e5m2': mag_table(5, 2, 15, 'ieee')}

for model in ['glimmer', 'qwen4']:
    M = R[model]['classes']
    G = M['GLOBAL']
    o = {'n': G['n'], 'max_abs': G['max_abs'], 'rms': math.sqrt(G['sum_x2'] / G['n'])}
    # headline relRMS per variant (global)
    o['relrms_global'] = {vn: relrms(G, vn) for vn in G['var']}
    o['zerocollapse_global'] = {vn: rate(G, vn, 'zerocollapse') for vn in ['e4m3fn', 'e4m3std', 'e5m2', 'e4m3fn_b6', 'e4m3fn_b8', 'e5m2_bias7', 'e4m3fn_nanbottom']}
    o['clip_global'] = {vn: G['var'][vn]['clip'] for vn in ['e4m3fn', 'e4m3std', 'e5m2', 'e4m3fn_bias15']}
    o['exact_global'] = {vn: rate(G, vn, 'exact') for vn in ['e4m3fn', 'e5m2']}
    # #32: unused codes (global byte_hist)
    o['unused_codes'] = {}
    for vn in ['e4m3fn', 'e4m3std', 'e5m2']:
        bh = np.array(G['var'][vn]['byte_hist'])
        o['unused_codes'][vn] = {'unused_of_256': int((bh == 0).sum()),
                                 'used': int((bh > 0).sum())}
    # #2: codes below 1 in magnitude; codes above max|w|; mass below 1
    o['code_allocation'] = {}
    lh = np.array(G['log_hist'], dtype=np.float64)
    edges = -40.0 + (np.arange(lh.size) + 1) / 32.0  # upper log2 edge per bin
    mass_below_1 = float(lh[edges <= 0].sum() / G['n'])
    for vn, tab in TAB.items():
        o['code_allocation'][vn] = {
            'codes_below_1_share': float((tab < 1).sum() / (2 * len(tab))),
            'codes_above_maxw_share': float((tab > G['max_abs']).sum() / (2 * len(tab))),
            'mass_below_1': mass_below_1}
    # #41: subnormal output share + input mass below smallest normal
    o['subnormal'] = {}
    for vn, sn in [('e4m3fn', 2.0**-6), ('e5m2', 2.0**-14)]:
        o['subnormal'][vn] = {'out_share': G['var'][vn]['subn_out'] / G['n'],
                              'input_mass_below_smallest_normal': float(lh[edges <= math.log2(sn)].sum() / G['n'])}
    # #18/#86: deciles of |x| from log_hist (glimmer mainly, compute for both)
    cdf = np.cumsum(lh) / G['n']
    dec = {}
    for q in [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]:
        i = int(np.searchsorted(cdf, q))
        dec[str(q)] = float(-40.0 + (i + 0.5) / 32.0)
    o['log2_deciles'] = dec
    # codes serving middle 90% (5th..95th pct magnitudes) for e4m3fn
    lo, hi = 2.0 ** dec['0.05'], 2.0 ** dec['0.95']
    tab = TAB['e4m3fn']
    o['codes_middle90_e4m3fn'] = float(((tab >= lo) & (tab <= hi)).sum() / len(tab))
    # #42: FTZ added error (e4m3fn)
    o['ftz_e4m3fn'] = {'relrms_ftz': math.sqrt(G['var']['e4m3fn']['sumsq_ftz'] / G['sum_x2']),
                       'relrms_base': relrms(G, 'e4m3fn')}
    # per-class tables
    cls_out = {}
    for cls, acc in M.items():
        if cls == 'GLOBAL': continue
        cls_out[cls] = {'n': acc['n'], 'max_abs': acc['max_abs'],
                        'relrms': {vn: relrms(acc, vn) for vn in ['e4m3fn', 'e5m2', 'e2m5fn', 'e3m4fn', 'e5m2fn', 'e6m1fn']},
                        'exact_e4m3fn': rate(acc, 'e4m3fn', 'exact'),
                        'exact_e5m2': rate(acc, 'e5m2', 'exact')}
    o['classes'] = cls_out
    OUT[model] = o

# #45: mantissa pattern shares (glimmer global, e4m3fn)
mh = np.array(R['glimmer']['classes']['GLOBAL']['var']['e4m3fn']['mant_hist'], dtype=np.float64)
OUT['glimmer']['mantissa_shares_e4m3fn'] = (mh / mh.sum()).tolist()
OUT['glimmer']['mantissa_counts_e4m3fn'] = mh.astype(int).tolist()
# #46 note: exponent hist is activations-side; weights exponent hist for reference:
OUT['glimmer']['exp_hist_e5m2_weights'] = R['glimmer']['classes']['GLOBAL']['var']['e5m2']['exp_hist']
print(json.dumps(OUT))
print('W2 DONE', flush=True)
