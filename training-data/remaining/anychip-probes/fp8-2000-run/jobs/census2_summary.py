#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 9: aggregates over model_census2.jsonl for the MODEL
census-bound cells. Damage model (stated in the family file): tensor damage
= clamped e4m3 rel-RMS at a per-tensor scale; layer damage = numel-weighted
pooled RMS of its tensors; multi-tensor totals use the independent-errors
sum d^2*numel. Prints one compact JSON."""
import json, re, struct
import numpy as np
P = os.path.expanduser('~/fp8-2000-run-out/model_census2.jsonl')
rows = [json.loads(l) for l in open(P)]
print('rows', len(rows), flush=True)
def layer_of(name):
    m = re.search(r'layers\.(\d+)\.', name)
    return int(m.group(1)) if m else -1
def role_of(name):
    if 'embed_tokens' in name: return 'embed'
    if 'lm_head' in name: return 'head'
    if 'norm' in name: return 'norm'
    if any(k in name for k in ('q_proj', 'k_proj', 'v_proj', 'o_proj')): return 'attn'
    if any(k in name for k in ('gate_proj', 'up_proj', 'down_proj')): return 'mlp'
    if 'mlp' in name or 'expert' in name: return 'mlp'
    if 'self_attn' in name: return 'attn'
    return 'other'
for r in rows:
    r['layer'] = layer_of(r['name']); r['role'] = role_of(r['name'])
    r['e2'] = r['e4m3']**2 * r['numel']
L = sorted({r['layer'] for r in rows if r['layer'] >= 0})
def pooled(rs):
    den = sum(r['numel'] for r in rs)
    return float(np.sqrt(sum(r['e2'] for r in rs)/max(den, 1))) if den else 0.0
lay = {}
for l in L:
    rs = [r for r in rows if r['layer'] == l]
    lay[l] = {'d': round(pooled(rs), 4),
              'd5': round(float(np.sqrt(sum(r['e5m2']**2 * r['numel'] for r in rs)/sum(r['numel'] for r in rs))), 4),
              'attn': round(pooled([r for r in rs if r['role'] == 'attn']), 4),
              'mlp': round(pooled([r for r in rs if r['role'] == 'mlp']), 4),
              'numel': sum(r['numel'] for r in rs)}
out = {'n_tensors': len(rows), 'n_layers': len(L)}
out['layer_damage'] = [lay[l]['d'] for l in L]
out['layer_damage_e5m2'] = [lay[l]['d5'] for l in L]
out['layer_attn'] = [lay[l]['attn'] for l in L]
out['layer_mlp'] = [lay[l]['mlp'] for l in L]
med = float(np.median([lay[l]['d'] for l in L]))
out['median_layer_damage'] = round(med, 4)
emb = [r for r in rows if r['role'] == 'embed']
out['embed_damage'] = round(pooled(emb), 4) if emb else None
out['embed_numel'] = sum(r['numel'] for r in emb)
norms = [r for r in rows if r['role'] == 'norm']
tot_e2 = sum(r['e2'] for r in rows)
out['norm_damage'] = round(pooled(norms), 4) if norms else None
out['norm_share_of_total_e2'] = round(sum(r['e2'] for r in norms)/tot_e2, 5) if norms else None
out['norm_numel'] = sum(r['numel'] for r in norms)
# protection value per param: first / median / last layer
def pp(l):
    return round(lay[l]['d']**2 * 1e6, 3)  # damage-energy per million params ~ d^2 (per-param)
out['protect_per_Mparam'] = {'first': pp(L[0]), 'last': pp(L[-1]),
                             'median_layer': round(med**2 * 1e6, 3),
                             'first_layer': L[0], 'last_layer': L[-1]}
mid = L[len(L)//3: 2*len(L)//3]
md = [lay[l]['d'] for l in mid]
out['middle_third'] = {'min': round(min(md), 4), 'max': round(max(md), 4),
                       'median': round(float(np.median(md)), 4),
                       'layers_over_1.5x_global_median': [l for l in mid if lay[l]['d'] > 1.5*med]}
out['mlp_gt_attn_layers'] = int(sum(1 for l in L if lay[l]['mlp'] > lay[l]['attn']))
out['attn_share_recipe_e2'] = round(sum(r['e2'] for r in rows if r['role'] == 'attn') /
                                    max(sum(r['e2'] for r in rows if r['role'] in ('attn', 'mlp')), 1e-30), 3)
gate = pooled([r for r in rows if 'gate_proj' in r['name']]); up = pooled([r for r in rows if 'up_proj' in r['name']])
down = pooled([r for r in rows if 'down_proj' in r['name']])
out['mlp_proj_damage'] = {'gate': round(gate, 4), 'up': round(up, 4), 'down': round(down, 4)}
if emb and emb[0].get('row_e4m3_sample'):
    out['embed_row_scale_damage'] = round(float(np.mean([r['row_e4m3_sample'] for r in emb if r.get('row_e4m3_sample')])), 4)
# proxy correlations (per layer): amax_over_p999 (numel-weighted) vs damage
def spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return round(float(np.corrcoef(ra, rb)[0, 1]), 3)
prox = []
for l in L:
    rs = [r for r in rows if r['layer'] == l]
    prox.append(sum(r['amax_over_p999']*r['numel'] for r in rs)/sum(r['numel'] for r in rs))
out['spearman_outlier_vs_damage'] = spearman(prox, [lay[l]['d'] for l in L])
out['spearman_range_vs_damage'] = out['spearman_outlier_vs_damage']
# top tensors by damage energy
srt = sorted(rows, key=lambda r: -r['e2'])
out['top1_share'] = round(srt[0]['e2']/tot_e2, 4)
out['top5_share'] = round(sum(r['e2'] for r in srt[:5])/tot_e2, 4)
out['top_tensor'] = {'name': srt[0]['name'], 'e4m3': round(srt[0]['e4m3'], 4), 'numel': srt[0]['numel']}
out['top5_names'] = [r['name'].split('layers.')[-1][:40] for r in srt[:5]]
# greedy protection at budgets (independent-errors model)
tot_bytes = sum(r['numel'] for r in rows)
def damage_after(protected):
    return float(np.sqrt(sum(r['e2'] for r in rows if r['name'] not in protected)/max(tot_bytes, 1)))
base = damage_after(set())
out['damage_all_fp8'] = round(base, 4)
for frac in (0.10,):
    budget = frac * tot_bytes
    greedy = sorted(rows, key=lambda r: -(r['e2']/r['numel']))
    prot = set(); used = 0
    for r in greedy:
        if used + r['numel'] <= budget: prot.add(r['name']); used += r['numel']
    out[f'greedy_floor_{frac}'] = round(damage_after(prot), 4)
    bylayer = sorted(L, key=lambda l: -lay[l]['d']**2)
    prot = set(); used = 0
    for l in bylayer:
        for r in rows:
            if r['layer'] == l and used + r['numel'] <= budget:
                prot.add(r['name']); used += r['numel']
    out[f'layer_rule_floor_{frac}'] = round(damage_after(prot), 4)
    byrole = sorted(rows, key=lambda r: (0 if r['role'] in ('norm', 'embed') else 1, -(r['e2']/r['numel'])))
    prot = set(); used = 0
    for r in byrole:
        if used + r['numel'] <= budget: prot.add(r['name']); used += r['numel']
    out[f'role_rule_floor_{frac}'] = round(damage_after(prot), 4)
    ends = set()
    for l in (L[0], L[-1]):
        for r in rows:
            if r['layer'] == l: ends.add(r['name'])
    out[f'ends_only_floor_{frac}'] = round(damage_after(ends), 4)
# cumulative conversion curves (#1467)
order = sorted(L, key=lambda l: -lay[l]['d'])
def curve(ordl):
    prot_e2 = tot_e2; vals = []
    srt_l = {l: sum(r['e2'] for r in rows if r['layer'] == l) for l in L}
    for l in ordl:
        prot_e2 -= srt_l[l]
        vals.append(round(float(np.sqrt(max(prot_e2, 0)/tot_bytes)), 4))
    return vals
out['curve_sensitivity_order'] = curve(order)
out['curve_reverse_order'] = curve(order[::-1])
# format-assignment rule (#1474): per layer pick e5m2 if its damage lower (oracle) vs range rule vs all-e4m3
oracle = float(np.sqrt(sum(min(r['e4m3'], r['e5m2'])**2 * r['numel'] for r in rows)/tot_bytes))
rule = 0.0
for r in rows:
    pick = r['e5m2'] if r['amax_over_p999'] > 30 else r['e4m3']
    rule += pick**2 * r['numel']
out['fmt_oracle'] = round(oracle, 4); out['fmt_range_rule'] = round(float(np.sqrt(rule/tot_bytes)), 4)
# worst layer per-row rescue (#1473)
worst = max(L, key=lambda l: lay[l]['d'])
wrs = [r for r in rows if r['layer'] == worst and r.get('row_e4m3_sample')]
second = sorted((lay[l]['d'] for l in L))[-2]
out['worst_layer'] = {'layer': worst, 'damage': lay[worst]['d'], 'second_worst': round(second, 4),
                      'row_scale_damage_sample': round(float(np.mean([r['row_e4m3_sample'] for r in wrs])), 4) if wrs else None}
# #1472 note: per-layer numel + damage are in the arrays above; at decode every
# layer is bandwidth-bound (time saved proportional to bytes), so the
# damage-per-ms ranking is computed in the family file from those arrays plus
# the prefill shape-rate map. No separate statistic printed here.
print('RESULT ' + json.dumps(out), flush=True)
print('DONE', flush=True)
