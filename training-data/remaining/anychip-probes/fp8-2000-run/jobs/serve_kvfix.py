#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 9: KV-leg repair. serve_torch1's kv leg was void:
in a single full forward the cache is written but never read back, so
kv_prec had no effect (bf16 and fp8 losses identical to 4 decimals).
This job measures FP8 KV the way it bites in serving: the sequence is
prefilled in two halves; the second half attends over the DEQUANTISED
stored cache. Loss on half 2 + planted-pair probe + decode agreement."""
import subprocess, time, json, math
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
import torch
torch.manual_seed(99)
DEV = 'cuda'
OUTP = os.path.expanduser('~/fp8-2000-run-out/serve_kvfix.json')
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




def gen_kv(model, lin, prompt, kv_prec, n=96):
    ids = prompt.clone().unsqueeze(0)
    _, kvs = forward(model, ids, lin, kv_prec)
    out = []
    cur = ids[:, -1:]
    with torch.no_grad():
        for _ in range(n):
            lg, kvs = forward(model, cur, lin, kv_prec, kvs)
            nxt = lg[:, -1].argmax(-1, keepdim=True)
            out.append(int(nxt.item())); cur = nxt
    return out

def loss_half2(model, lin, kv_prec, data, bs=8):
    # loss on the second half of each row, attending over the stored cache
    ids = data[:bs].to(DEV)
    half = ids.shape[1]//2
    tot = 0.0
    with torch.no_grad():
        _, kv = forward(model, ids[:, :half], lin, kv_prec)
        lg, _ = forward(model, ids[:, half:-1], lin, kv_prec, kv)
        tot = torch.nn.functional.cross_entropy(lg.float().reshape(-1, V), ids[:, half+1:].reshape(-1)).item()
    return round(tot, 4)
def pair_half(model, lin, kv_prec, ctx, trials=8):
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
if 'kvfix' not in CK:
    res = {}
    for nm, (m, l) in (('bf16w', (M, linb)), ('fp8w', (PM, linf))):
        for prec in ('bf16', 'fp8'):
            res[f'{nm}_{prec}kv_loss512'] = loss_half2(m, l, prec, corpus)
    for ctx in (1024, 4096):
        gg = torch.Generator().manual_seed(31)
        big = torch.randint(0, V, (8, ctx), generator=gg)
        for nm, (m, l) in (('bf16w', (M, linb)), ('fp8w', (PM, linf))):
            for prec in ('bf16', 'fp8'):
                res[f'{nm}_{prec}kv_loss_ctx{ctx}'] = loss_half2(m, l, prec, big, bs=4)
        res[f'pair_bf16kv_{ctx}'] = pair_half(PM, linf, 'bf16', ctx)
        res[f'pair_fp8kv_{ctx}'] = pair_half(PM, linf, 'fp8', ctx)
        hb(f'kvfix ctx {ctx} done')
    CK['kvfix'] = res; save()
if 'kvdrift' not in CK:
    # greedy continuation agreement: fp8 weights + fp8 KV vs fp8 weights + bf16 KV
    res = {}
    prompts = corpus[:4, :32].to(DEV)
    for prec in ('bf16', 'fp8'):
        ag = []
        for pi in range(4):
            a = gen_kv(PM, linf, prompts[pi], prec, 96)
            b = gen_kv(M, linb, prompts[pi], 'bf16', 96)
            ag.append(sum(1 for x, y in zip(a, b) if x == y)/len(a))
        res[f'fp8w_{prec}kv_vs_bf16full'] = round(sum(ag)/len(ag), 3)
    # and bf16 weights with fp8 KV vs bf16 full
    ag = []
    for pi in range(4):
        a = gen_kv(M, linb, prompts[pi], 'fp8', 96)
        b = gen_kv(M, linb, prompts[pi], 'bf16', 96)
        ag.append(sum(1 for x, y in zip(a, b) if x == y)/len(a))
    res['bf16w_fp8kv_vs_bf16full'] = round(sum(ag)/len(ag), 3)
    hb(f'kvdrift: {res}')
    CK['kvdrift'] = res; save()
print('RESULT ' + json.dumps(CK, default=str)[:1200], flush=True)
hb('DONE')
