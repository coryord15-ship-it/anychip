#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 9: ATTN generation-behaviour legs on the miniature.
 #1321 beam search under FP8 KV: beam-set divergence vs rescoring
 #1366 greedy flip positions vs per-position entropy (confident strikes?)
 #1307/#1308 speculative KV format mismatch (draft FP8 KV -> BF16 verifier
        and reverse): acceptance change vs matched arms
 #1132 BF16 decode for the first k tokens, then FP8 decode
Per-leg checkpointing to attn_spec.json."""
import subprocess, time, json, math
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
import torch
torch.manual_seed(99)
DEV = 'cuda'
OUTP = os.path.expanduser('~/fp8-2000-run-out/attn_spec.json')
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


# ---------- beam search (#1321) ----------
def beam_gen(model, lin, kv_prec, prompt, width=4, n=48):
    # KV-threaded beam search: each beam carries its own cache, so the
    # kv_prec arm genuinely reads quantised cache back at every step
    ids = prompt.clone().unsqueeze(0)
    with torch.no_grad():
        lg, kvs = forward(model, ids, lin, kv_prec)
        beams = [(ids[0].tolist(), 0.0, kvs, lg[0, -1])]
        for _ in range(n):
            cand = []
            for seq, sc, bk, bl in beams:
                lp = torch.log_softmax(bl.float(), -1)
                top = lp.topk(width)
                for v, idx in zip(top.values.tolist(), top.indices.tolist()):
                    cand.append((seq + [idx], sc + v, bk, idx))
            cand.sort(key=lambda t: -t[1])
            newbeams = []
            for seq, sc, bk, tok in cand[:width]:
                lg2, kvs2 = forward(model, torch.tensor([[tok]], device=DEV), lin, kv_prec, bk)
                newbeams.append((seq, sc, kvs2, lg2[0, -1]))
            beams = newbeams
    return [b[0] for b in beams]
if 'beam' not in CK:
    res = {}
    prompts = corpus[:4, :32].to(DEV)
    for pi in range(4):
        a = beam_gen(M, linb, 'bf16', prompts[pi])
        b = beam_gen(M, linb, 'fp8', prompts[pi])
        same_top = a[0] == b[0]
        set_overlap = len(set(tuple(x) for x in a) & set(tuple(x) for x in b))/4
        res[f'p{pi}'] = {'top_identical': same_top, 'beam_set_overlap': set_overlap}
        hb(f'beam p{pi}: top same {same_top} overlap {set_overlap}')
    CK['beam'] = res; save()
# ---------- flip entropy (#1366) ----------
if 'flipent' not in CK:
    res = {'flip_ent': [], 'all_ent': [], 'flips': 0, 'steps': 0}
    prompts = corpus[:6, :32].to(DEV)
    with torch.no_grad():
        for pi in range(6):
            ids = prompts[pi].clone().unsqueeze(0)
            _, kvb = forward(M, ids, linb); _, kvf = forward(M, ids, linf)
            curb = curf = ids[:, -1:]
            for _ in range(96):
                lb, kvb = forward(M, curb, linb, 'bf16', kvb)
                lf, kvf = forward(PM, curf, linf, 'bf16', kvf)
                pb = torch.softmax(lb[0, -1].float(), -1)
                ent = float((-(pb*torch.log(pb + 1e-12)).sum()))
                tb = int(lb[0, -1].argmax()); tf = int(lf[0, -1].argmax())
                res['all_ent'].append(round(ent, 3)); res['steps'] += 1
                if tb != tf:
                    res['flips'] += 1; res['flip_ent'].append(round(ent, 3))
                curb = torch.tensor([[tb]], device=DEV); curf = torch.tensor([[tf]], device=DEV)
    import numpy as np
    res['flip_rate'] = round(res['flips']/max(res['steps'], 1), 4)
    res['mean_ent_all'] = round(float(np.mean(res['all_ent'])), 3)
    res['mean_ent_flips'] = round(float(np.mean(res['flip_ent'])), 3) if res['flip_ent'] else None
    res['frac_flips_above_median_ent'] = round(float(np.mean([e > np.median(res['all_ent']) for e in res['flip_ent']])), 3) if res['flip_ent'] else None
    hb(f"flipent: {res['flip_rate']} flips, ent all {res['mean_ent_all']} flips {res['mean_ent_flips']}")
    CK['flipent'] = {k: v for k, v in res.items() if k not in ('flip_ent', 'all_ent')}; save()
# ---------- speculative KV mismatch (#1307/#1308) ----------
def _trunc(kvs, length):
    r = []
    for kk, vv in kvs:
        if isinstance(kk, dict):
            r.append(({'q': kk['q'][:, :, :length], 's': kk['s']}, {'q': vv['q'][:, :, :length], 's': vv['s']}))
        else:
            r.append((kk[:, :, :length], vv[:, :, :length]))
    return r
def spec_mismatch(n_tok=96, k=4):
    """Draft and verifier are the same BF16 model; only the KV precision each
    side writes/reads differs. Pending-logits discipline as in serve_torch2."""
    prompts = corpus[:4, :32].to(DEV)
    out = {}
    for arm in ('matched_bf16', 'matched_fp8', 'draftfp8_verbf16', 'draftbf16_verfp8'):
        draft_prec = 'fp8' if 'draftfp8' in arm or arm == 'matched_fp8' else 'bf16'
        ver_prec = 'fp8' if 'verfp8' in arm or arm == 'matched_fp8' else 'bf16'
        acc_tot = 0; prop_tot = 0
        with torch.no_grad():
            for pi in range(4):
                seq = prompts[pi].clone().unsqueeze(0)
                lg, dkv = forward(M, seq, linb, draft_prec)
                dpend = int(lg[0, -1].argmax())
                lg, vkv = forward(M, seq, linb, ver_prec)
                vpend = int(lg[0, -1].argmax())
                gen = 0
                while gen < n_tok:
                    base = seq.shape[1]
                    props = [dpend]
                    dk = dkv
                    for j in range(1, k):
                        lg, dk = forward(M, torch.tensor([[props[-1]]], device=DEV), linb, draft_prec, dk)
                        props.append(int(lg[0, -1].argmax()))
                    prop_tot += k
                    lg, vkv_r = forward(M, torch.tensor([props], device=DEV), linb, ver_prec, vkv)
                    L = lg[0].argmax(-1).tolist()
                    preds = [vpend] + L[:-1]
                    nacc = 0
                    while nacc < k and preds[nacc] == props[nacc]:
                        nacc += 1
                    acc_tot += nacc
                    follow = preds[nacc] if nacc < k else L[k-1]
                    newtok = props[:nacc] + [follow]
                    gen += len(newtok)
                    seq = torch.cat([seq, torch.tensor([newtok], device=DEV)], 1)
                    vkv = _trunc(vkv_r, base + nacc)
                    lg, vkv = forward(M, torch.tensor([[follow]], device=DEV), linb, ver_prec, vkv)
                    vpend = int(lg[0, -1].argmax())
                    dkv = _trunc(dk, base + max(nacc-1, 0))
                    for tok in (newtok[max(nacc-1, 0):] if nacc >= 1 else newtok):
                        lg, dkv = forward(M, torch.tensor([[tok]], device=DEV), linb, draft_prec, dkv)
                    dpend = int(lg[0, -1].argmax())
        out[arm] = round(acc_tot/max(prop_tot, 1), 3)
        hb(f'spec mismatch {arm}: accept {out[arm]}')
    return out
if 'specmis' not in CK:
    CK['specmis'] = spec_mismatch(); save()
# ---------- switch decode (#1132) ----------
def gen_switch(prompt, switch_at, n=128):
    ids = prompt.clone().unsqueeze(0)
    _, kv = forward(M, ids, linb)
    cur = ids[:, -1:]; out = []
    with torch.no_grad():
        for i in range(n):
            model, lin = (M, linb) if i < switch_at else (PM, linf)
            lg, kv = forward(model, cur, lin, 'bf16', kv)
            cur = lg[:, -1].argmax(-1, keepdim=True); out.append(int(cur.item()))
    return out
if 'switch' not in CK:
    res = {}
    prompts = corpus[:4, :32].to(DEV)
    base = None
    for sw in (0, 8, 32, 10**9):
        ag = []
        for pi in range(4):
            g = gen_switch(prompts[pi], sw)
            if sw == 10**9: ref = g
            ag.append(g)
        if sw == 10**9: base = ag
    for sw in (0, 8, 32):
        ags = []
        for pi in range(4):
            g = gen_switch(prompts[pi], sw)
            ags.append(sum(1 for x, y in zip(g, base[pi]) if x == y)/len(g))
        res[f'agree_switch{sw}'] = round(sum(ags)/len(ags), 3)
        hb(f'switch {sw}: agree with all-bf16 {res[f"agree_switch{sw}"]}')
    CK['switch'] = res; save()
print('RESULT ' + json.dumps({k: (list(v)[:6] if isinstance(v, dict) else v) for k, v in CK.items()}, default=str)[:1000], flush=True)
hb('DONE')
