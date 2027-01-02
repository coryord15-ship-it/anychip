import json, os
p = os.path.expanduser('~/fp8-2000-run-out/edge_tensor.json')
R = json.load(open(p))
out = {k: R[k] for k in ('422', '423', '412', '413', '383') if k in R}
# add per-type subnormal/flush shares from the census detail
pt = R.get('census_per_tensor', {})
agg = {}
for name, c in pt.items():
    n = name.lower()
    if 'embed' in n or 'lm_head' in n or 'output' in n: t = 'embed_head'
    elif 'norm' in n: t = 'norm'
    elif any(k in n for k in ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'qkv', 'attn')): t = 'attn'
    elif any(k in n for k in ('gate', 'up_proj', 'down_proj', 'mlp', 'ffn')): t = 'ffn'
    elif 'expert' in n or 'moe' in n or 'router' in n: t = 'moe'
    else: t = 'other'
    a = agg.setdefault(t, {'n': 0, 'e4_sub': 0, 'e4_flush0': 0, 'e5_sub': 0, 'amax': 0.0})
    a['n'] += c['n']; a['e4_sub'] += c['e4_sub']; a['e4_flush0'] += c['e4_flush0']; a['e5_sub'] += c['e5_sub']
    a['amax'] = max(a['amax'], c['amax'])
out['subnormal_by_type'] = {t: {'values': a['n'], 'e4m3fn_subnormal_share': a['e4_sub'] / max(a['n'], 1),
                                'e4m3fn_flush_to_zero_share': a['e4_flush0'] / max(a['n'], 1),
                                'e5m2_subnormal_share': a['e5_sub'] / max(a['n'], 1),
                                'amax': a['amax']} for t, a in agg.items()}
g = {'n': 0, 'e4_sub': 0, 'e4_flush0': 0, 'e5_sub': 0}
for a in agg.values():
    for k in g: g[k] += a[k]
out['subnormal_global'] = {'e4m3fn_subnormal_share': g['e4_sub'] / g['n'],
                           'e4m3fn_flush_to_zero_share': g['e4_flush0'] / g['n'],
                           'e5m2_subnormal_share': g['e5_sub'] / g['n']}
print(json.dumps(out, default=float))
