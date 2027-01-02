#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 9: SERVE torch engine, part 1.
A miniature decoder LM served two ways on the 9070: BF16 weights, and FP8
weights (e4m3 codes + per-tensor scales, native _scaled_mm GEMMs, dynamic
per-tensor activation scales). Legs: speed split, generation drift,
KV-cache arms, sampling behaviour. Per-leg checkpointing.
Cells: 1601 1602 1603 1609 1610 1614 1615 1616 1628 1629 1630 1631 1632
1647 1648 1669 1680 1681 1683 1684 1687 1689 (+ ATTN/MIXED riders)."""
import subprocess, time, json, math
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
import torch
torch.manual_seed(99)
DEV = 'cuda'
OUTP = os.path.expanduser('~/fp8-2000-run-out/serve_torch1.json')
CK = {}
if os.path.exists(OUTP):
    CK = json.load(open(OUTP))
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

# ---------- leg 1: speed split ----------
if 'speed' not in CK:
    res = {}
    for name, model, lin in (('bf16', M, linb), ('fp8', PM, linf)):
        for plen in (64, 512, 2048):
            ids = torch.randint(0, V, (1, plen), device=DEV)
            with torch.no_grad():
                for _ in range(2): forward(model, ids, lin)
                torch.cuda.synchronize(); s = time.time()
                for _ in range(5): forward(model, ids, lin)
                torch.cuda.synchronize()
                pre = plen*5/(time.time()-s)
                # decode: 64 single steps with KV
                _, kvs = forward(model, ids, lin)
                nxt = ids[:, -1:]
                for _ in range(4): forward(model, nxt, lin, 'bf16', kvs)
                torch.cuda.synchronize(); s = time.time()
                for _ in range(64): _, kvs = forward(model, nxt, lin, 'bf16', kvs)
                torch.cuda.synchronize()
                dec = 64/(time.time()-s)
            res[f'{name}_pre{plen}'] = round(pre, 1); res[f'{name}_dec{plen}'] = round(dec, 2)
            hb(f'speed {name} plen {plen}: pre {pre:.0f} tok/s dec {dec:.2f} tok/s')
    CK['speed'] = res; save()
# ---------- leg 2: drift ----------
if 'drift' not in CK:
    prompts = corpus[:8, :32].to(DEV)
    def gen(model, lin, prompt, n=256, temp=0.0):
        ids = prompt.clone().unsqueeze(0)
        _, kvs = forward(model, ids, lin)
        out = []
        cur = ids[:, -1:]
        with torch.no_grad():
            for _ in range(n):
                lg, kvs = forward(model, cur, lin, 'bf16', kvs)
                if temp == 0: nxt = lg[:, -1].argmax(-1, keepdim=True)
                else: nxt = torch.multinomial(torch.softmax(lg[:, -1].float()/temp, -1), 1)
                out.append(int(nxt.item())); cur = nxt
        return out
    rows = []
    for pi in range(8):
        a = gen(M, linb, prompts[pi]); b = gen(PM, linf, prompts[pi])
        fd = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        agree = sum(1 for x, y in zip(a, b) if x == y)/len(a)
        rows.append({'prompt': pi, 'first_div': fd, 'agree_frac': round(agree, 3)})
        hb(f'drift prompt {pi}: first_div {fd} agree {agree:.3f}')
    # prefill/decode cross arms
    cross = {}
    for pname, (pm_, pl_, dm_, dl_) in {'fp8pre_bf16dec': (PM, linf, M, linb), 'bf16pre_fp8dec': (M, linb, PM, linf)}.items():
        ids = prompts[0].clone().unsqueeze(0)
        _, kvs = forward(pm_, ids, pl_)
        cur = ids[:, -1:]; out = []
        with torch.no_grad():
            for _ in range(128):
                lg, kvs = forward(dm_, cur, dl_, 'bf16', kvs)
                cur = lg[:, -1].argmax(-1, keepdim=True); out.append(int(cur.item()))
        base = gen(M, linb, prompts[0], 128)
        fd = next((i for i, (x, y) in enumerate(zip(out, base)) if x != y), None)
        cross[pname] = {'first_div_vs_bf16': fd}
        hb(f'cross {pname}: first_div {fd}')
    CK['drift'] = {'rows': rows, 'cross': cross}; save()
# ---------- leg 3: KV arms ----------
if 'kv' not in CK:
    res = {}
    base = loss_of(M, linb, 'bf16')
    res['bf16_kv_loss'] = round(base, 4)
    res['fp8w_bf16kv_loss'] = round(loss_of(PM, linf, 'bf16'), 4)
    res['fp8w_fp8kv_loss'] = round(loss_of(PM, linf, 'fp8'), 4)
    res['bf16w_fp8kv_loss'] = round(loss_of(M, linb, 'fp8'), 4)
    hb(f"kv losses: {res}")
    # context-length loss growth + planted-pair recall-loss probe
    gg = torch.Generator().manual_seed(31)
    for ctx in (1024, 4096):
        data = torch.randint(0, V, (16, ctx), generator=gg)
        lb = loss_of(M, linb, 'bf16', data=data, bs=4); lf = loss_of(M, linb, 'fp8', data=data, bs=4)
        res[f'loss_bf16kv_ctx{ctx}'] = round(lb, 4); res[f'loss_fp8kv_ctx{ctx}'] = round(lf, 4)
        hb(f'ctx {ctx}: bf16kv loss {lb:.4f} fp8kv {lf:.4f}')
    def pair_loss(model, lin, kv_prec, ctx, trials=8):
        # loss on the value token after its key is repeated at the end
        tot = 0.0
        g2 = torch.Generator().manual_seed(47)
        with torch.no_grad():
            for t in range(trials):
                ids = torch.randint(0, V, (1, ctx), generator=g2).to(DEV)
                key = int(torch.randint(100, 200, (1,), generator=g2)); val = int(torch.randint(1000, 1100, (1,), generator=g2))
                pos = int(torch.randint(ctx//4, ctx//2, (1,), generator=g2))
                ids[0, pos] = key; ids[0, pos+1] = val; ids[0, -1] = key
                lg, _ = forward(model, ids, lin, kv_prec)
                tot += torch.nn.functional.cross_entropy(lg[0, -1].float().unsqueeze(0), torch.tensor([val], device=DEV)).item()
        return tot/trials
    for ctx in (1024, 4096):
        res[f'pair_bf16_ctx{ctx}'] = round(pair_loss(M, linb, 'bf16', ctx), 3)
        res[f'pair_fp8kv_ctx{ctx}'] = round(pair_loss(M, linb, 'fp8', ctx), 3)
        hb(f'pair ctx {ctx}: bf16 {res[f"pair_bf16_ctx{ctx}"]} fp8kv {res[f"pair_fp8kv_ctx{ctx}"]}')
    CK['kv'] = res; save()
# ---------- leg 4: sampling ----------
if 'sampling' not in CK:
    res = {}
    prompts = corpus[:4, :32].to(DEV)
    def gen(model, lin, prompt, n=128, temp=0.7, seed=3):
        torch.manual_seed(seed)
        ids = prompt.clone().unsqueeze(0)
        _, kvs = forward(model, ids, lin)
        cur = ids[:, -1:]; out = []
        with torch.no_grad():
            for _ in range(n):
                lg, kvs = forward(model, cur, lin, 'bf16', kvs)
                nxt = torch.multinomial(torch.softmax(lg[:, -1].float()/temp, -1), 1)
                out.append(int(nxt.item())); cur = nxt
        return out
    for temp in (0.2, 0.7, 1.2):
        ag = []
        for pi in range(4):
            a = gen(M, linb, prompts[pi], temp=temp); b = gen(PM, linf, prompts[pi], temp=temp)
            ag.append(sum(1 for x, y in zip(a, b) if x == y)/len(a))
        res[f'agree_temp{temp}'] = round(sum(ag)/len(ag), 3)
        hb(f'sampling temp {temp}: agree {res[f"agree_temp{temp}"]}')
    # logprob shift on corpus
    with torch.no_grad():
        ids = corpus[:16].to(DEV)
        la, _ = forward(M, ids[:, :-1], linb); lb, _ = forward(PM, ids[:, :-1], linf)
        pa = torch.log_softmax(la.float(), -1); pb = torch.log_softmax(lb.float(), -1)
        tgt = ids[:, 1:]
        dlp = (pa.gather(-1, tgt.unsqueeze(-1)) - pb.gather(-1, tgt.unsqueeze(-1))).abs()
        res['logprob_abs_delta_mean'] = round(dlp.mean().item(), 4)
        res['logprob_abs_delta_p99'] = round(dlp.quantile(0.99).item(), 4)
    CK['sampling'] = res; save()
print('RESULT ' + json.dumps({k: (list(v)[:6] if isinstance(v, dict) else v) for k, v in CK.items()}, default=str)[:1200], flush=True)
hb('DONE')
