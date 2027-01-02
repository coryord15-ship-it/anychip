import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""Zero-blocked SERVE legs on the session-9 miniature engine (engine code
copied verbatim from jobs/serve_torch2.py):
#1636 preempt/resume output consistency by precision (swap / recompute /
cross-precision-KV resume vs uninterrupted).
#1673 scheduler fairness: the family sim rerun with bimodal decode
lengths, waits split by request class."""
import time, json, math, random
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
import torch
torch.manual_seed(99)
DEV = 'cuda'
assert '9070' in torch.cuda.get_device_name(0)
OUT = os.path.expanduser('~/fp8-2000-run-out')
res = {}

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
g = torch.Generator().manual_seed(5)
corpus = torch.randint(0, V, (64, 256), generator=g)

# ---------------- #1636 preempt/resume ----------------
def snap_kv(kvs, kv_prec):
    out = []
    for k, v in kvs:
        if kv_prec == 'fp8':
            out.append(({'q': k['q'].clone(), 's': k['s'].clone()}, {'q': v['q'].clone(), 's': v['s'].clone()}))
        else:
            out.append((k.clone(), v.clone()))
    return out
def convert_kv(kvs, from_prec, to_prec):
    out = []
    for k, v in kvs:
        if from_prec == 'bf16' and to_prec == 'fp8':
            out.append((q_kv(k), q_kv(v)))
        elif from_prec == 'fp8' and to_prec == 'bf16':
            out.append((deq_kv(k), deq_kv(v)))
        else:
            out.append((k, v))
    return out
def gen(model, lin, kv_prec, prompt, n_tok, mode='none', at=32, distract=None, chunk=None):
    seq = prompt.clone().unsqueeze(0)
    out = []
    with torch.no_grad():
        lg, kv = forward(model, seq, lin, kv_prec)
        cur = lg[:, -1].argmax(-1, keepdim=True)
        for step in range(n_tok):
            out.append(int(cur.item()))
            if step + 1 == at and mode != 'none':
                if mode == 'swap':
                    saved = snap_kv(kv, kv_prec)
                    if distract is not None:
                        dseq = distract.clone().unsqueeze(0)
                        dlg, dkv = forward(model, dseq, lin, kv_prec)
                        dcur = dlg[:, -1].argmax(-1, keepdim=True)
                        for _ in range(16):
                            dlg, dkv = forward(model, dcur, lin, kv_prec, dkv)
                            dcur = dlg[:, -1].argmax(-1, keepdim=True)
                    kv = saved
                elif mode == 'recompute':
                    # KV discarded; the whole sequence so far is re-prefilled and
                    # its last-position logits ARE the next-token prediction -
                    # skip this step's normal advance forward.
                    full = torch.cat([seq] + [torch.tensor([[t]], device=DEV) for t in out], 1)
                    lg2, kv = forward(model, full, lin, kv_prec, None, chunk)
                    cur = lg2[:, -1].argmax(-1, keepdim=True)
                    continue
                elif mode == 'crosskv':
                    other = 'fp8' if kv_prec == 'bf16' else 'bf16'
                    kv = convert_kv(kv, kv_prec, other)
                    # continue decoding with kv read under the ORIGINAL precision flag
                    # semantics: stored form changed; forward must read with the new form
                    kv_prec = other
            if step + 1 < n_tok:
                lg, kv = forward(model, cur, lin, kv_prec, kv)
                cur = lg[:, -1].argmax(-1, keepdim=True)
    return out
def agree(a, b):
    n = min(len(a), len(b))
    fd = next((i for i in range(n) if a[i] != b[i]), None)
    return round(sum(1 for i in range(n) if a[i] == b[i]) / n, 3), fd

prompts = [corpus[i, :48] for i in range(4)]
distract = corpus[10, :48]
p1636 = {}
CONFIGS = (('bf16w_bf16kv', M, linb, 'bf16'), ('fp8w_bf16kv', PM, linf, 'bf16'), ('fp8w_fp8kv', PM, linf, 'fp8'))
for cname, model, lin, kvp in CONFIGS:
    base = [gen(model, lin, kvp, prompts[i].to(DEV), 96) for i in range(4)]
    for mode, kw in (('swap', {}), ('recompute', {}), ('recompute_chunk64', {'chunk': 64}), ('crosskv', {})):
        ags, fds = [], []
        for i in range(4):
            r = gen(model, lin, kvp, prompts[i].to(DEV), 96, mode=mode.split('_')[0], distract=distract.to(DEV), **kw)
            a, fd = agree(base[i], r); ags.append(a); fds.append(fd)
        p1636[f'{cname}_{mode}'] = {'agree_mean': round(sum(ags) / len(ags), 3), 'first_div': fds}
        hb(f'1636 {cname} {mode}: agree {ags} firstdiv {fds}')
res['p1636'] = p1636

# ---------------- #1673 fairness sim ----------------
CKS = {}
p = os.path.expanduser('~/fp8-2000-run-out/serve_torch2.json')
if os.path.exists(p):
    CKS = json.load(open(p)).get('conc', {})
MEAS_B = (1, 2, 4, 8, 16, 32)
def step_ms(name, B):
    for mb in MEAS_B:
        if B <= mb and f'{name}_step_B{mb}' in CKS:
            return CKS[f'{name}_step_B{mb}']
    return {'bf16': 4.91, 'fp8': 6.14}[name]
def simulate_mixed(name, lam, dur=120.0, seed=3):
    rng = random.Random(seed)
    t = 0.0; queue = []; running = []
    waits = {'short': [], 'long': []}; lat = {'short': [], 'long': []}
    done = {'short': 0, 'long': 0}
    next_arr = rng.expovariate(lam)
    while t < dur:
        while next_arr <= t:
            short = rng.random() < 0.5
            glen = rng.choice([8, 16, 24]) if short else rng.choice([256, 384, 512])
            queue.append({'arr': next_arr, 'glen': glen, 'cls': 'short' if short else 'long', 'svc': 0})
            next_arr += rng.expovariate(lam)
        take = queue[:max(0, 32 - len(running))]; queue = queue[len(take):]
        for r in take:
            waits[r['cls']].append(t - r['arr']); running.append(r)
        if not running:
            t = next_arr if next_arr > t else t + 0.001
            continue
        dt = step_ms(name, len(running)) / 1000.0
        t += dt
        nxt = []
        for r in running:
            r['glen'] -= 1; r['svc'] += dt
            if r['glen'] <= 0:
                done[r['cls']] += 1; lat[r['cls']].append(t - r['arr'])
            else:
                nxt.append(r)
        running = nxt
    def stats(v):
        v = sorted(v)
        return {'mean': round(sum(v) / max(len(v), 1), 3), 'p95': round(v[int(0.95 * len(v))] if v else -1, 3), 'n': len(v)}
    return {'done': done, 'wait_short': stats(waits['short']), 'wait_long': stats(waits['long']),
            'lat_short': stats(lat['short']), 'lat_long': stats(lat['long'])}
s1673 = {}
for name in ('bf16', 'fp8'):
    for lam in (0.5, 2.0, 6.0):
        s1673[f'{name}_lam{lam}'] = simulate_mixed(name, lam)
        hb(f'1673 {name} lam{lam}: {s1673[f"{name}_lam{lam}"]}')
res['s1673'] = s1673

with open(f'{OUT}/why2_serve_a.json', 'w') as fh: json.dump(res, fh, indent=1)
hb('WROTE why2_serve_a.json')
print('DONE')
