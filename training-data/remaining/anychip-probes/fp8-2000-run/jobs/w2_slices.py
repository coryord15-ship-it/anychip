import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
import json, math
R = json.load(open(os.path.expanduser('~/fp8-2000-run-out/weights_stats.json')))
def relrms(acc, vn):
    va = acc['var'][vn]
    return math.sqrt(va['sumsq'] / acc['sum_x2']) if acc['sum_x2'] else 0.0
for model in ['glimmer']:
    M = R[model]['classes']; G = M['GLOBAL']
    print(model, 'n', G['n'], 'max_abs', G['max_abs'], 'rms', math.sqrt(G['sum_x2'] / G['n']), 'n_tensors', R[model]['n_tensors'])
    print('unmatched sample:', list(R[model]['unmatched'].items())[:6])
    for vn in G['var']:
        va = G['var'][vn]
        print(f"  {vn}: relRMS {relrms(G, vn):.6f} zerocollapse {va['zerocollapse']/G['n']:.6f} clip {va['clip']} exact {va['exact']/G['n']:.5f}")
    for cls, acc in M.items():
        if cls == 'GLOBAL': continue
        print(f"  [{cls}] n {acc['n']} max {acc['max_abs']:.4g} fn {relrms(acc,'e4m3fn'):.5f} e5m2 {relrms(acc,'e5m2'):.5f} e3m4fn {relrms(acc,'e3m4fn'):.5f} e2m5fn {relrms(acc,'e2m5fn'):.5f} e6m1fn {relrms(acc,'e6m1fn'):.5f} exact_fn {acc['var']['e4m3fn']['exact']/acc['n']:.5f}")
    print('byte_hist e4m3fn nonzero codes:', sum(1 for v in G['var']['e4m3fn']['byte_hist'] if v > 0))
    print('byte_hist e5m2 nonzero codes:', sum(1 for v in G['var']['e5m2']['byte_hist'] if v > 0))
print('SLICES DONE', flush=True)
