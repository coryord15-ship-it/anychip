import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""WHY W17 + W15 + W18: analysis of the cap9/act2 series + stats +
reservoir bins on the PC. No GPU.
W17: lag-k amax prediction error from the exact per-step series.
W15: cadence anatomy - within-tensor amax movement vs cross-tensor
     spread; breaching tensors named.
W18: cache_s distribution anatomy vs KV baseline."""
import json, time, os, struct
import numpy as np
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
D = os.path.expanduser('~/fp8-2000-run-out')
res = {}

def lag_stats(series):
    per_tensor = {}
    pooled = {k: [] for k in (1, 2, 4, 8, 32)}
    for name, s in series.items():
        a = np.array(s['amax'], dtype=np.float64)
        if len(a) < 40 or np.median(a) <= 0: continue
        per_tensor[name] = a
        for k in pooled:
            if len(a) > k:
                err = np.abs(a[k:] - a[:-k]) / np.maximum(a[k:], 1e-30)
                pooled[k].append(float(np.median(err)))
    return per_tensor, {k: float(np.median(v)) for k, v in pooled.items() if v}

for model, fn in (('qwen4', 'act2_qwen4.series.json'), ('glimmer', 'act2_glimmer_base.series.json')):
    series = json.load(open(f'{D}/{fn}'))
    pt, pooled = lag_stats(series)
    # step-to-step jump tail per tensor (breachers)
    tails = {}
    for name, a in pt.items():
        r = a[1:] / np.maximum(a[:-1], 1e-30)
        tails[name] = {'p99_jump': float(np.percentile(r, 99)), 'max_jump': float(r.max()),
                       'frac_steps_jump_gt_25pct': float((np.abs(r - 1) > 0.25).mean())}
    top = sorted(tails.items(), key=lambda kv: -kv[1]['p99_jump'])[:6]
    res[f'w17_{model}'] = {'lag_median_err': pooled, 'n_tensors': len(pt),
                           'top_breachers': {k: v for k, v in top}}
    hb(f'W17 {model}: lag medians {pooled} over {len(pt)} tensors; top breacher {top[0][0]} p99 jump {top[0][1]["p99_jump"]:.2f}')

# W15: cross-tensor amax spread (the pool regime) vs within-tensor step movement
series = json.load(open(f'{D}/act2_qwen4.series.json'))
pt, _ = lag_stats(series)
final_amax = np.array([a[-1] for a in pt.values()])
within = np.array([np.median(np.abs(a[1:] - a[:-1]) / np.maximum(a[1:], 1e-30)) for a in pt.values()])
res['w15'] = {'cross_tensor_amax_spread_p90_p10': float(np.percentile(final_amax, 90) / np.percentile(final_amax, 10)),
              'within_tensor_lag1_median_err': float(np.median(within)),
              'within_tensor_lag1_p90': float(np.percentile(within, 90))}
hb(f"W15: cross-tensor amax spread p90/p10 {res['w15']['cross_tensor_amax_spread_p90_p10']:.1f}x vs within-tensor lag-1 median {res['w15']['within_tensor_lag1_median_err']:.3f}")

# W18: cache_s anatomy from stats.json + reservoir bins (gen class)
stats = json.load(open(f'{D}/cap9_qwen4_gen.stats.json'))
def load_bin(path):
    entries = {}
    with open(path, 'rb') as f:
        n = struct.unpack('<I', f.read(4))[0]
        for _ in range(n):
            nl = struct.unpack('<H', f.read(2))[0]
            name = f.read(nl).decode()
            total, seen = struct.unpack('<Q Q', f.read(16))
            nr = struct.unpack('<I', f.read(4))[0]
            entries[name] = np.frombuffer(f.read(4 * nr), dtype=np.float32).copy()
    return entries
bins = load_bin(f'{D}/cap9_qwen4_gen.bin')
def classify(name):
    n = name.lower()
    if 'cache_s' in n or 'state' in n: return 'cache_s'
    if 'cache_k' in n or 'cache_v' in n or 'kcache' in n or 'vcache' in n: return 'kv'
    return 'other'
groups = {}
for name, arr in bins.items():
    if arr.size < 1000: continue
    g = classify(name)
    a = np.abs(arr.astype(np.float64))
    top = np.sort(a)[::-1]
    k1 = max(1, int(0.01 * a.size))
    groups.setdefault(g, []).append({
        'name': name, 'amax_over_rms': float(a.max() / (np.sqrt((arr.astype(np.float64) ** 2).mean()) + 1e-30)),
        'top1pct_energy_share': float((top[:k1] ** 2).sum() / (a ** 2).sum()),
        'kurtosis': float(((arr - arr.mean()) ** 4).mean() / (arr.var() ** 2 + 1e-30))})
summ = {}
for g, rows in groups.items():
    summ[g] = {'n': len(rows),
               'amax_over_rms_med': float(np.median([r['amax_over_rms'] for r in rows])),
               'top1pct_energy_med': float(np.median([r['top1pct_energy_share'] for r in rows])),
               'kurtosis_med': float(np.median([r['kurtosis'] for r in rows])),
               'worst': sorted(rows, key=lambda r: -r['amax_over_rms'])[:3]}
res['w18'] = summ
for g, s in summ.items():
    hb(f"W18 {g}: n={s['n']} amax/rms med {s['amax_over_rms_med']:.1f} top1% energy {s['top1pct_energy_med']:.3f} kurtosis {s['kurtosis_med']:.1f}")
res['w18_names_sample'] = {'cache_s': [r['name'] for r in summ.get('cache_s', {}).get('worst', [])],
                           'kv_count': summ.get('kv', {}).get('n', 0)}
with open(f'{D}/why2_w17w15w18.json', 'w') as fh: json.dump(res, fh, indent=1)
hb('WROTE why2_w17w15w18.json')
print('DONE')
