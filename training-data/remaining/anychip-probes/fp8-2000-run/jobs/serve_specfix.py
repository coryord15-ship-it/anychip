#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 9: speculative-decoding repair. serve_torch2's spec
leg was void (its draft loop re-fed the last prompt token into a cache
that already held it; the bf16/bf16 self-check failed and every
acceptance printed 0.0). This job uses the pending-logits discipline
(the form attn_spec's spec_mismatch self-validated with matched_bf16 =
1.000) with SEPARATE draft models: 4-layer drafts MD4 (bf16) / PD4
(fp8-packed) against 8-layer verifiers M (bf16) / PM (fp8). Arms serve
SERVE 1611/1612/1613 and MIXED 1119/1120. Invariant checked per arm:
spec output must equal the VERIFIER's plain greedy output."""
import subprocess, time, json, math
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
import torch
torch.manual_seed(99)
DEV = 'cuda'
OUTP = os.path.expanduser('~/fp8-2000-run-out/serve_specfix.json')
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


MD4 = to_dev(make_model(nl=4))
PD4 = pack_model(MD4)
def _trunc(kvs, length):
    r = []
    for kk, vv in kvs:
        if isinstance(kk, dict):
            r.append(({'q': kk['q'][:, :, :length], 's': kk['s']}, {'q': vv['q'][:, :, :length], 's': vv['s']}))
        else:
            r.append((kk[:, :, :length], vv[:, :, :length]))
    return r
def spec_run(tm, tl, dm, dl, prompt, n_tok=96, k=4):
    seq = prompt.clone().unsqueeze(0)
    with torch.no_grad():
        lg, dkv = forward(dm, seq, dl, 'bf16')
        dpend = int(lg[0, -1].argmax())
        lg, vkv = forward(tm, seq, tl, 'bf16')
        vpend = int(lg[0, -1].argmax())
        out = []; acc = 0; prop = 0
        while len(out) < n_tok:
            base = seq.shape[1]
            props = [dpend]; dk = dkv
            for j in range(1, k):
                lg, dk = forward(dm, torch.tensor([[props[-1]]], device=DEV), dl, 'bf16', dk)
                props.append(int(lg[0, -1].argmax()))
            prop += k
            lg, vkv_r = forward(tm, torch.tensor([props], device=DEV), tl, 'bf16', vkv)
            L = lg[0].argmax(-1).tolist()
            preds = [vpend] + L[:-1]
            nacc = 0
            while nacc < k and preds[nacc] == props[nacc]:
                nacc += 1
            acc += nacc
            follow = preds[nacc] if nacc < k else L[k-1]
            newtok = props[:nacc] + [follow]
            out.extend(newtok)
            seq = torch.cat([seq, torch.tensor([newtok], device=DEV)], 1)
            vkv = _trunc(vkv_r, base + nacc)
            lg, vkv = forward(tm, torch.tensor([[follow]], device=DEV), tl, 'bf16', vkv)
            vpend = int(lg[0, -1].argmax())
            dkv = _trunc(dk, base + max(nacc-1, 0))
            for tok in (newtok[max(nacc-1, 0):] if nacc >= 1 else newtok):
                lg, dkv = forward(dm, torch.tensor([[tok]], device=DEV), dl, 'bf16', dkv)
            dpend = int(lg[0, -1].argmax())
    return out[:n_tok], acc/max(prop, 1)
def plain_greedy(m, l, prompt, n=96):
    ids = prompt.clone().unsqueeze(0)
    _, kvs = forward(m, ids, l, 'bf16')
    out = []; cur = ids[:, -1:]
    with torch.no_grad():
        for _ in range(n):
            lg, kvs = forward(m, cur, l, 'bf16', kvs)
            cur = lg[:, -1].argmax(-1, keepdim=True); out.append(int(cur.item()))
    return out
if 'specfix' not in CK:
    res = {}
    prompts = corpus[:4, :32].to(DEV)
    arms = {'bf16draft_bf16ver': (M, linb, MD4, linb), 'fp8draft_bf16ver': (M, linb, PD4, linf),
            'bf16draft_fp8ver': (PM, linf, MD4, linb), 'fp8draft_fp8ver': (PM, linf, PD4, linf)}
    for name, (tm, tl, dm, dl) in arms.items():
        accs = []; match = 0; tstart = time.time(); tot_tok = 0
        for pi in range(4):
            out, a = spec_run(tm, tl, dm, dl, prompts[pi])
            ref = plain_greedy(tm, tl, prompts[pi])
            match += int(out == ref)
            accs.append(a); tot_tok += len(out)
        el = time.time() - tstart
        res[name] = {'accept_rate': round(sum(accs)/len(accs), 3),
                     'matches_verifier_greedy': f'{match}/4',
                     'spec_tok_s': round(tot_tok/el, 1)}
        hb(f'specfix {name}: {res[name]}')
    for nm, (m, l) in (('plain_bf16', (M, linb)), ('plain_fp8', (PM, linf))):
        tstart = time.time(); tot = 0
        for pi in range(4):
            tot += len(plain_greedy(m, l, prompts[pi]))
        res[nm + '_tok_s'] = round(tot/(time.time() - tstart), 1)
    CK['specfix'] = res; save()
print('RESULT ' + json.dumps(CK, default=str)[:1100], flush=True)
hb('DONE')
