#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 9: prefix-sharing repair. serve_torch2's prefix leg
used single full forwards, so its fp8-KV arms never read the cache back
(void; bf16/fp8 losses identical). This job does the two-stage form:
prefix forward writes the cache, suffix forward reads it back."""
import subprocess, time, json, math
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
import torch
torch.manual_seed(99)
DEV = 'cuda'
OUTP = os.path.expanduser('~/fp8-2000-run-out/serve_prefixfix.json')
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
        k = torch.cat([pk, k], 2); v = torch.cat([pv, v], 2)
    newkv = (q_kv(k), q_kv(v)) if kv_prec == 'fp8' else (k, v)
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


if 'prefixfix' not in CK:
    gg = torch.Generator().manual_seed(23)
    prefix = torch.randint(0, V, (1, 512), generator=gg).to(DEV)
    sufA = torch.randint(0, V, (1, 128), generator=gg).to(DEV)
    sufB = torch.randint(0, V, (1, 128), generator=gg).to(DEV)
    def suffix_loss(model, lin, kvp, sfx):
        with torch.no_grad():
            _, pkv = forward(model, prefix, lin, kvp)
            lg, _ = forward(model, sfx[:, :-1], lin, kvp, pkv)
            return round(torch.nn.functional.cross_entropy(lg.float().reshape(-1, V), sfx[:, 1:].reshape(-1)).item(), 4)
    res = {}
    for nm, (m, l) in (('bf16', (M, linb)), ('fp8', (PM, linf))):
        for kvp in ('bf16', 'fp8'):
            res[f'{nm}_{kvp}kv_sufA'] = suffix_loss(m, l, kvp, sufA)
            res[f'{nm}_{kvp}kv_sufB'] = suffix_loss(m, l, kvp, sufB)
        hb(f'prefixfix {nm}: {res}')
    CK['prefixfix'] = res; save()
print('RESULT ' + json.dumps(CK, default=str)[:800], flush=True)
hb('DONE')
