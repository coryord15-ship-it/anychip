#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 9: ATTN/MIXED hybrid legs on the miniature engine.
Hybrid models mix BF16 and FP8-packed blocks/projections:
 #1281 Q-only vs K-only vs V-only FP8 damage (+ attention entropy)
 #1095 FP8 attention (BF16 MLP) vs all-FP8 at long context
 #1162 early-blocks FP8 vs late-blocks FP8
 #1097 INT8 KV cache + FP8 attention vs BF16 KV (needle pair probe)
 #1338 position-split damage (prefix tokens vs suffix tokens)
 #1352 confidence calibration (ECE) under FP8 attention
Per-leg checkpointing to attn_qkv.json."""
import subprocess, time, json, math
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
import torch
torch.manual_seed(99)
DEV = 'cuda'
OUTP = os.path.expanduser('~/fp8-2000-run-out/attn_qkv.json')
CK = {}
if os.path.exists(OUTP): CK = json.load(open(OUTP))
def save():
    with open(OUTP, 'w') as f: json.dump(CK, f, indent=1, default=str)

V, D, NL, NH, FF = 2048, 512, 8, 8, 2048
HD = D // NH
class Block:
    pass
def make_model(seed=7, nl=NL, d=D):
    g = torch.Generator().manual_seed(seed)
    m = {'emb': torch.randn(V, d, generator=g)*0.05, 'blocks': [], 'lnf': (torch.ones(d), torch.zeros(d)),
         'head': torch.randn(d, V, generator=g)*0.05, 'd': d, 'nl': nl}
    for i in range(nl):
        b = {'ln1': (torch.ones(d), torch.zeros(d)), 'ln2': (torch.ones(d), torch.zeros(d)),
             'wq': torch.randn(d, d, generator=g)/math.sqrt(d), 'wk': torch.randn(d, d, generator=g)/math.sqrt(d),
             'wv': torch.randn(d, d, generator=g)/math.sqrt(d), 'wo': torch.randn(d, d, generator=g)/math.sqrt(d),
             'w1': torch.randn(d, FF, generator=g)/math.sqrt(d), 'w2': torch.randn(FF, d, generator=g)/math.sqrt(FF)}
        m['blocks'].append(b)
    return m
def to_dev(m):
    f = lambda t: t.to(DEV, torch.bfloat16)
    m2 = {'emb': f(m['emb']), 'head': f(m['head']), 'lnf': (f(m['lnf'][0]), f(m['lnf'][1])), 'd': m['d'], 'nl': m['nl'], 'blocks': []}
    for b in m['blocks']:
        m2['blocks'].append({k: (f(v[0]), f(v[1])) if isinstance(v, tuple) else f(v) for k, v in b.items()})
    return m2
# ---- FP8 weight pack: per-tensor e4m3 codes + scale, B column-major for _scaled_mm
def pack_w(w_bf):
    wf = w_bf.float()
    s = (wf.abs().max()/448.0).clamp(min=1e-12)
    q = (wf/s).to(torch.float8_e4m3fn)
    return {'q': q, 's': s, 'bt': q.t().contiguous().t(), 'shape': tuple(w_bf.shape)}
def pack_model(m):
    pm = {'emb': m['emb'], 'head': pack_w(m['head']), 'lnf': m['lnf'], 'd': m['d'], 'nl': m['nl'], 'blocks': []}
    for b in m['blocks']:
        pb = {}
        for k, v in b.items():
            pb[k] = pack_w(v) if k.startswith('w') else v
        pm['blocks'].append(pb)
    return pm
def lin_bf(x, w):
    return x @ w
def lin_fp8(x, pw):
    shp = x.shape
    xf = x.float().reshape(-1, shp[-1])
    sa = (xf.abs().max()/448.0).clamp(min=1e-12)
    qa = (xf/sa).to(torch.float8_e4m3fn)
    out = torch._scaled_mm(qa, pw['bt'], scale_a=sa, scale_b=pw['s'], out_dtype=torch.bfloat16)
    return out.reshape(*shp[:-1], pw['shape'][1])
def ln(x, prm):
    mu = x.float().mean(-1, keepdim=True); var = x.float().var(-1, unbiased=False, keepdim=True)
    return ((x.float()-mu)/torch.sqrt(var+1e-5)*prm[0].float() + prm[1].float()).to(torch.bfloat16)
def gelu(x):
    return torch.nn.functional.gelu(x.float()).to(torch.bfloat16)
def attn(x, b, lin, kv=None, kv_prec='bf16'):
    B, T, _ = x.shape
    q = lin(x, b['wq']).view(B, T, NH, HD).transpose(1, 2)
    k = lin(x, b['wk']).view(B, T, NH, HD).transpose(1, 2)
    v = lin(x, b['wv']).view(B, T, NH, HD).transpose(1, 2)
    if kv is not None:
        pk, pv = kv
        if kv_prec == 'fp8':
            pk = deq_kv(pk); pv = deq_kv(pv)
        elif kv_prec == 'int8':
            pk = deq_kv_i(pk); pv = deq_kv_i(pv)
        k = torch.cat([pk, k], 2); v = torch.cat([pv, v], 2)
    if kv_prec == 'fp8':
        newkv = (q_kv(k), q_kv(v))
    elif kv_prec == 'int8':
        newkv = (q_kv_i(k), q_kv_i(v))
    else:
        newkv = (k, v)
    S = k.shape[2]
    mask = torch.full((T, S), float('-inf'), device=DEV)
    mask = torch.triu(mask, diagonal=S-T+1).unsqueeze(0).unsqueeze(0) if T > 1 else None
    sc = torch.matmul(q.float(), k.float().transpose(-1, -2))/math.sqrt(HD)
    if mask is not None: sc = sc + mask
    p = torch.softmax(sc, -1)
    o = torch.matmul(p, v.float()).to(torch.bfloat16)
    o = o.transpose(1, 2).reshape(B, T, D)
    return lin(o, b['wo']), newkv
def q_kv(t):
    s = (t.float().abs().max()/448.0).clamp(min=1e-12)
    return {'q': (t.float()/s).to(torch.float8_e4m3fn), 's': s}
def deq_kv(p):
    return (p['q'].float()*p['s']).to(torch.bfloat16)
def forward(m, ids, lin, kv_prec='bf16', kvs=None, chunk=None):
    x = m['emb'][ids]
    newkvs = []
    T = ids.shape[1]
    if chunk and T > chunk:
        # chunked prefill: process in chunks, threading KV
        outs = []
        pos = 0; ck = kvs
        while pos < T:
            seg = ids[:, pos:pos+chunk]
            o, ck = forward(m, seg, lin, kv_prec, ck, None)
            outs.append(o); pos += chunk
        return torch.cat(outs, 1), ck
    for i, b in enumerate(m['blocks']):
        kv = kvs[i] if kvs else None
        a, nkv = attn(ln(x, b['ln1']), b, lin, kv, kv_prec)
        x = x + a; newkvs.append(nkv)
        h = ln(x, b['ln2'])
        x = x + lin(gelu(lin(h, b['w1'])), b['w2'])
    logits = lin(ln(x, m['lnf']), m['head']) if not isinstance(m['head'], dict) else lin_fp8(ln(x, m['lnf']), m['head'])
    return logits, newkvs

hb('building models')
M = to_dev(make_model())
PM = pack_model(M)
linb = lin_bf
def linf(x, w):
    return lin_fp8(x, w) if isinstance(w, dict) else lin_bf(x, w)
# corpus for loss eval: structured pseudo-text token ids
g = torch.Generator().manual_seed(5)
corpus = torch.randint(0, V, (64, 256), generator=g)

def loss_of(model, lin, kv_prec='bf16', chunk=None, data=None, bs=16):
    data = corpus if data is None else data
    tot = 0.0; nb = 0
    with torch.no_grad():
        for s in range(0, data.shape[0], bs):
            ids = data[s:s+bs].to(DEV)
            lg, _ = forward(model, ids[:, :-1], lin, kv_prec, None, chunk)
            tot += torch.nn.functional.cross_entropy(lg.float().reshape(-1, V), ids[:, 1:].reshape(-1)).item(); nb += 1
    return tot/nb



def q_kv_i(t):
    # per-channel (last-dim) int8 quantisation of a KV tensor
    s = (t.float().abs().amax(dim=(0, 1, 2), keepdim=True)/127.0).clamp(min=1e-12)
    return {'qi': (t.float()/s).round().clamp(-127, 127).to(torch.int8), 's': s}
def deq_kv_i(p):
    return (p['qi'].float()*p['s']).to(torch.bfloat16)

def hybrid(pack_attn=None, pack_mlp=None, pack_layers=None, pack_projs=None):
    """Build a model mixing M (bf16) and PM (fp8-packed) parts.
    pack_layers: set of layer idx to take fully from PM.
    pack_projs: set of projection names to pack in every layer."""
    m2 = {'emb': M['emb'], 'head': M['head'], 'lnf': M['lnf'], 'd': D, 'nl': NL, 'blocks': []}
    for i, b in enumerate(M['blocks']):
        pb = PM['blocks'][i]
        nb = {}
        for k, v in b.items():
            take = False
            if pack_layers is not None and i in pack_layers: take = True
            if pack_projs is not None and k in pack_projs: take = True
            if pack_attn and k in ('wq', 'wk', 'wv', 'wo'): take = True
            if pack_mlp and k in ('w1', 'w2'): take = True
            nb[k] = pb[k] if (take and isinstance(pb[k], dict)) else v
        m2['blocks'].append(nb)
    return m2
def linf2(x, w):
    return lin_fp8(x, w) if isinstance(w, dict) else lin_bf(x, w)
def attn_entropy(model, data):
    # mean attention entropy at the last layer via a manual pass on one batch
    ids = data[:4].to(DEV)
    x = model['emb'][ids]
    ent = None
    with torch.no_grad():
        for i, b in enumerate(model['blocks']):
            h = ln(x, b['ln1'])
            q = linf2(h, b['wq']).view(4, -1, NH, HD).transpose(1, 2)
            k = linf2(h, b['wk']).view(4, -1, NH, HD).transpose(1, 2)
            v = linf2(h, b['wv']).view(4, -1, NH, HD).transpose(1, 2)
            sc = torch.matmul(q.float(), k.float().transpose(-1, -2))/math.sqrt(HD)
            T = sc.shape[-1]
            mask = torch.triu(torch.full((T, T), float('-inf'), device=DEV), 1)
            p = torch.softmax(sc + mask, -1)
            if i == NL-1:
                ent = float((-(p*torch.log(p + 1e-12)).sum(-1)).mean())
            o = torch.matmul(p, v.float()).to(torch.bfloat16).transpose(1, 2).reshape(4, -1, D)
            x = x + linf2(o, b['wo'])
            h2 = ln(x, b['ln2'])
            x = x + linf2(gelu(linf2(h2, b['w1'])), b['w2'])
    return ent
if 'hybrids' not in CK:
    res = {}
    arms = {'q_only': hybrid(pack_projs={'wq'}), 'k_only': hybrid(pack_projs={'wk'}),
            'v_only': hybrid(pack_projs={'wv'}), 'attn_only': hybrid(pack_attn=True),
            'mlp_only': hybrid(pack_mlp=True), 'early4': hybrid(pack_layers={0, 1, 2, 3}),
            'late4': hybrid(pack_layers={4, 5, 6, 7})}
    res['loss_bf16'] = round(loss_of(M, linb), 4)
    res['loss_allfp8'] = round(loss_of(PM, linf), 4)
    res['ent_bf16'] = round(attn_entropy(M, corpus[:4]), 3)
    for nm, hm in arms.items():
        res[f'loss_{nm}'] = round(loss_of(hm, linf2), 4)
        hb(f'hybrid {nm}: loss {res[f"loss_{nm}"]}')
    res['ent_attnfp8'] = round(attn_entropy(arms['attn_only'], corpus[:4]), 3)
    res['ent_allfp8'] = round(attn_entropy(PM, corpus[:4]), 3)
    # long-context arm for 1095
    gg = torch.Generator().manual_seed(17)
    long_data = torch.randint(0, V, (16, 2048), generator=gg)
    res['loss_attn_only_ctx2048'] = round(loss_of(arms['attn_only'], linf2, 'bf16', data=long_data, bs=4), 4)
    res['loss_allfp8_ctx2048'] = round(loss_of(PM, linf, 'bf16', data=long_data, bs=4), 4)
    res['loss_bf16_ctx2048'] = round(loss_of(M, linb, 'bf16', data=long_data, bs=4), 4)
    CK['hybrids'] = res; save()
if 'pos_split' not in CK:
    # 1338: loss on the first half (context) vs second half (continuation) positions
    def split_loss(model, lin):
        ids = corpus[:16].to(DEV)
        with torch.no_grad():
            lg, _ = forward(model, ids[:, :-1], lin)
            lp = torch.nn.functional.cross_entropy(lg.float().reshape(-1, V), ids[:, 1:].reshape(-1), reduction='none').view(16, -1)
        return round(lp[:, :127].mean().item(), 4), round(lp[:, 127:].mean().item(), 4)
    res = {}
    for nm, (m, l) in (('bf16', (M, linb)), ('fp8', (PM, linf))):
        a, b = split_loss(m, l)
        res[f'{nm}_context'] = a; res[f'{nm}_continuation'] = b
        hb(f'pos_split {nm}: context {a} continuation {b}')
    CK['pos_split'] = res; save()
if 'ece' not in CK:
    # 1352: expected calibration error of the top-1 prediction on corpus next-token
    def ece(model, lin):
        ids = corpus[:32].to(DEV)
        with torch.no_grad():
            lg, _ = forward(model, ids[:, :-1], lin)
            p = torch.softmax(lg.float(), -1)
            conf, pred = p.max(-1)
            tgt = ids[:, 1:]
            bins = torch.linspace(0, 1, 11, device=DEV)
            tot = 0.0
            for bi in range(10):
                m = (conf >= bins[bi]) & (conf < bins[bi+1])
                if m.sum() > 0:
                    tot += float(m.float().mean()) * abs(float((pred[m] == tgt[m]).float().mean()) - float(conf[m].mean()))
        return round(tot, 4)
    res = {'ece_bf16': ece(M, linb), 'ece_fp8': ece(PM, linf),
           'ece_attnfp8': ece(hybrid(pack_attn=True), linf2)}
    hb(f'ece: {res}')
    CK['ece'] = res; save()

if 'int8kv' not in CK:
    res = {}
    gg = torch.Generator().manual_seed(47)
    def pair_loss_kv(model, lin, kv_prec, ctx, trials=8):
        # two-half threaded: the second half attends over the stored
        # (quantised) cache - a single full forward never reads it back
        tot = 0.0
        g2 = torch.Generator().manual_seed(47)
        with torch.no_grad():
            for t in range(trials):
                ids = torch.randint(0, V, (1, ctx), generator=g2).to(DEV)
                key = int(torch.randint(100, 200, (1,), generator=g2)); val = int(torch.randint(1000, 1100, (1,), generator=g2))
                pos = int(torch.randint(ctx//4, ctx//2, (1,), generator=g2))
                ids[0, pos] = key; ids[0, pos+1] = val; ids[0, -1] = key
                half = ctx//2
                _, kv = forward(model, ids[:, :half], lin, kv_prec)
                lg, _ = forward(model, ids[:, half:], lin, kv_prec, kv)
                tot += torch.nn.functional.cross_entropy(lg[0, -1].float().unsqueeze(0), torch.tensor([val], device=DEV)).item()
        return round(tot/trials, 3)
    for ctx in (1024, 4096):
        res[f'pair_bf16kv_{ctx}'] = pair_loss_kv(PM, linf, 'bf16', ctx)
        res[f'pair_int8kv_{ctx}'] = pair_loss_kv(PM, linf, 'int8', ctx)
        res[f'pair_fp8kv_{ctx}'] = pair_loss_kv(PM, linf, 'fp8', ctx)
        hb(f'int8kv ctx {ctx}: {res}')
    CK['int8kv'] = res; save()
print('RESULT ' + json.dumps({k: list(v)[:10] if isinstance(v, dict) else v for k, v in CK.items()}, default=str)[:1000], flush=True)
hb('DONE')
