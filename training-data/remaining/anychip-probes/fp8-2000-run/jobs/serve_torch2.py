#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 9: SERVE torch engine, part 2.
Speculative decoding arms, concurrency/batching, scheduler simulation from
measured step times, chunked prefill, activation-quant add-on, requantise
identity, static-scale calibration, flash-attention benefit, retrieval/
rerank toys, precision routing, load/swap accounting, uptime drift.
Cells: 1604 1605 1606 1607 1608 1611 1612 1613 1617 1618 1619 1620 1634
1635 1633 1644 1645 1646 1656 1657 1658 1664 1665 1666 1667 1670 1672
1673 1674 1675 1676 1682 1685 1686 1622 1623 1624 (+ riders)."""
import subprocess, time, json, math
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
import torch
torch.manual_seed(99)
DEV = 'cuda'
OUTP = os.path.expanduser('~/fp8-2000-run-out/serve_torch2.json')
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


# ---------- leg A: speculative decoding ----------
def kv_trunc(kvs, length):
    out = []
    for e in kvs:
        k, v = e
        out.append((k[:, :, :length], v[:, :, :length]))
    return out
def spec_run(target, tlin, draft, dlin, prompt, n_tok=128, k=4):
    # KV discipline: each model's kv covers exactly the accepted sequence;
    # the last forward's logits give that model's next-token prediction.
    seq = prompt.clone().unsqueeze(0)
    with torch.no_grad():
        lg, tkv = forward(target, seq, tlin)
        tpend = int(lg[0, -1].argmax())
        lg, dkv = forward(draft, seq, dlin)
        dpend = int(lg[0, -1].argmax())
        gen = []; proposed = accepted = rounds = 0
        while len(gen) < n_tok:
            rounds += 1
            base_len = seq.shape[1]
            props = [dpend]
            dkv_r = dkv
            for j in range(1, k):
                lg, dkv_r = forward(draft, torch.tensor([[props[-1]]], device=DEV), dlin, 'bf16', dkv_r)
                props.append(int(lg[0, -1].argmax()))
            proposed += k
            pin = torch.tensor([props], device=DEV)
            lg, tkv_r = forward(target, pin, tlin, 'bf16', tkv)
            L = lg[0].argmax(-1).tolist()  # L[i] = target prediction after props[i]
            preds = [tpend] + L[:-1]       # prediction compared against props[i]
            nacc = 0
            while nacc < k and preds[nacc] == props[nacc]:
                nacc += 1
            accepted += nacc
            follow = preds[nacc] if nacc < k else L[k-1]
            newtok = props[:nacc] + [follow]
            gen.extend(newtok)
            seq = torch.cat([seq, torch.tensor([newtok], device=DEV)], 1)
            tkv = kv_trunc(tkv_r, base_len + nacc)
            lg, tkv = forward(target, torch.tensor([[follow]], device=DEV), tlin, 'bf16', tkv)
            tpend = int(lg[0, -1].argmax())
            dkv = kv_trunc(dkv_r, base_len + max(nacc-1, 0)) if nacc >= 1 else dkv
            # draft must process every new token it has not seen: props[nacc-1..] unseen tail + follow
            seen = base_len + max(nacc-1, 0)
            for tok in newtok[max(nacc-1, 0):] if nacc >= 1 else newtok:
                lg, dkv = forward(draft, torch.tensor([[tok]], device=DEV), dlin, 'bf16', dkv)
                seen += 1
            dpend = int(lg[0, -1].argmax())
    return {'accept_rate': round(accepted/max(proposed, 1), 3), 'rounds': rounds,
            'tokens': len(gen), 'gen': gen[:n_tok]}
def plain_gen(model, lin, prompt, n_tok=128):
    seq = prompt.clone().unsqueeze(0)
    with torch.no_grad():
        _, kv = forward(model, seq, lin)
        out = []; cur = seq[:, -1:]
        for _ in range(n_tok):
            lg, kv = forward(model, cur, lin, 'bf16', kv)
            cur = lg[:, -1].argmax(-1, keepdim=True); out.append(int(cur.item()))
    return out
if 'spec' not in CK:
    MD4 = to_dev(make_model(seed=11, nl=4)); PD4 = pack_model(MD4)
    res = {}
    prompts = corpus[:4, :32].to(DEV)
    plain0 = plain_gen(M, linb, prompts[0])
    for name, (tm, tl, dm, dl) in {'bf16draft_bf16tgt': (M, linb, MD4, linb),
                                   'fp8draft_bf16tgt': (M, linb, PD4, linf),
                                   'bf16draft_fp8tgt': (PM, linf, MD4, linb),
                                   'fp8draft_fp8tgt': (PM, linf, PD4, linf)}.items():
        accs = []; tstart = time.time(); toks = 0; gen0 = None
        for pi in range(4):
            r = spec_run(tm, tl, dm, dl, prompts[pi])
            accs.append(r['accept_rate']); toks += r['tokens']
            if pi == 0: gen0 = r['gen']
        el = time.time()-tstart
        res[name] = {'accept_rate': round(sum(accs)/len(accs), 3), 'tok_s': round(toks/el, 2)}
        if name == 'bf16draft_bf16tgt':
            res[name]['matches_plain_target_greedy'] = (gen0 == plain0)
        hb(f'spec {name}: accept {res[name]["accept_rate"]} tok/s {res[name]["tok_s"]}')
    tstart = time.time()
    for pi in range(4): plain_gen(M, linb, prompts[pi])
    res['plain_bf16_tok_s'] = round(4*128/(time.time()-tstart), 2)
    tstart = time.time()
    for pi in range(4): plain_gen(PM, linf, prompts[pi])
    res['plain_fp8_tok_s'] = round(4*128/(time.time()-tstart), 2)
    hb(f"plain: bf16 {res['plain_bf16_tok_s']} fp8 {res['plain_fp8_tok_s']} tok/s")
    CK['spec'] = res; save()

# ---------- leg B: concurrency ----------
if 'conc' not in CK:
    res = {}
    ctx = 512
    for name, model, lin in (('bf16', M, linb), ('fp8', PM, linf)):
        for B in (1, 2, 4, 8, 16, 32):
            ids = torch.randint(0, V, (B, ctx), device=DEV)
            with torch.no_grad():
                _, kvs = forward(model, ids, lin)
                cur = ids[:, -1:]
                for _ in range(3): forward(model, cur, lin, 'bf16', kvs)
                torch.cuda.synchronize(); s = time.time(); steps = 40
                for _ in range(steps): _, kvs = forward(model, cur, lin, 'bf16', kvs)
                torch.cuda.synchronize()
                step = (time.time()-s)/steps
            res[f'{name}_step_B{B}'] = round(step*1000, 2)
            res[f'{name}_agg_B{B}'] = round(B/step, 1)
            hb(f'conc {name} B{B}: step {step*1000:.1f} ms agg {B/step:.1f} tok/s')
    # jitter at B=8
    for name, model, lin in (('bf16', M, linb), ('fp8', PM, linf)):
        ids = torch.randint(0, V, (8, ctx), device=DEV)
        times = []
        with torch.no_grad():
            _, kvs = forward(model, ids, lin)
            cur = ids[:, -1:]
            for _ in range(60):
                torch.cuda.synchronize(); s = time.time()
                _, kvs = forward(model, cur, lin, 'bf16', kvs)
                torch.cuda.synchronize(); times.append(time.time()-s)
        times.sort()
        res[f'{name}_jitter_p50'] = round(times[30]*1000, 2); res[f'{name}_jitter_p95'] = round(times[57]*1000, 2)
    # contention error: same row solo vs in batch of 16
    ids1 = torch.randint(0, V, (1, 256), device=DEV)
    ids16 = torch.cat([ids1, torch.randint(0, V, (15, 256), device=DEV)], 0)
    with torch.no_grad():
        l1, _ = forward(M, ids1, linb); l16, _ = forward(M, ids16, linb)
        res['batch_logit_delta_bf16'] = round((l1[0]-l16[0]).abs().max().item(), 5)
        l1, _ = forward(PM, ids1, linf); l16, _ = forward(PM, ids16, linf)
        res['batch_logit_delta_fp8'] = round((l1[0]-l16[0]).abs().max().item(), 5)
    # memory accounting (measured parameter/KV sizes)
    nparam = sum(t.numel() for t in [M['emb'], M['head']] ) + sum(sum(v.numel() for v in b.values() if not isinstance(v, tuple)) for b in M['blocks'])
    res['params'] = nparam
    res['weights_GB_bf16'] = round(nparam*2/1e9, 3); res['weights_GB_fp8'] = round(nparam*1/1e9, 3)
    kv_tok_bf16 = NL*2*D*2; kv_tok_fp8 = NL*2*D*1
    res['kv_bytes_per_tok_bf16'] = kv_tok_bf16; res['kv_bytes_per_tok_fp8'] = kv_tok_fp8
    for budget in (12e9,):
        for nm, wb, kvb in (('bf16', nparam*2, kv_tok_bf16), ('fp8', nparam*1, kv_tok_fp8)):
            res[f'maxctx_B8_{nm}'] = int((budget-wb)//(8*kvb))
            res[f'maxbatch_ctx2048_{nm}'] = int((budget-wb)//(2048*kvb))
    hb(f"conc mem: {res['weights_GB_bf16']} vs {res['weights_GB_fp8']} GB; maxctx B8 {res['maxctx_B8_bf16']} vs {res['maxctx_B8_fp8']}")
    CK['conc'] = res; save()
print('PART1 ' + json.dumps(list(CK.keys())), flush=True)
hb('PART1 DONE')

# ---------- leg C: scheduler simulation from measured step times ----------
if 'sched' not in CK and 'conc' in CK:
    import random
    conc = CK['conc']
    # service model: prefill at measured prefill rate (from serve_torch1 if present, else decode-step proxy),
    # decode steps at the B-dependent step time; single engine, continuous batching approximated by
    # step time at the running batch size.
    MEAS_B = (1, 2, 4, 8, 16, 32)
    def step_ms(name, B):
        for mb in MEAS_B:
            if B <= mb: return conc[f'{name}_step_B{mb}']
        return conc[f'{name}_step_B32']
    def simulate(name, lam, dur=120.0, policy='fcfs', seed=3, burst=False, deadline=None):
        rng = random.Random(seed)
        t = 0.0; queue = []; running = []  # running: dicts with remaining decode steps
        waits = []; done = 0; rejected = 0; lat = []
        next_arr = rng.expovariate(lam)
        prefill_s = {'bf16': 0.004, 'fp8': 0.0025}  # per 512-token prompt, placeholder replaced below
        while t < dur:
            while next_arr <= t:
                plen = rng.choice([128, 512, 512, 2048])
                glen = rng.choice([32, 128, 128, 512])
                queue.append({'arr': next_arr, 'plen': plen, 'glen': glen, 'prio': rng.random()})
                next_arr += (rng.expovariate(lam) * (0.15 if burst and (int(t) % 20) < 4 else 1.0))
            if policy == 'largest_batch' and queue and not running:
                take = queue[:]; queue = []
            elif policy == 'priority' and queue:
                queue.sort(key=lambda r: -r['prio']); take = queue[:8]; queue = queue[8:]
            else:
                take = queue[:max(0, 32-len(running))]; queue = queue[len(take):]
            for r in take:
                r['wait'] = t - r['arr']; waits.append(r['wait']); running.append(r)
            if not running:
                t = next_arr if next_arr > t else t + 0.001
                continue
            B = len(running)
            dt = step_ms(name, B)/1000.0
            t += dt
            nxt = []
            for r in running:
                r['glen'] -= 1
                if r['glen'] <= 0:
                    done += 1; lat.append(t - r['arr'])
                else:
                    nxt.append(r)
            running = nxt
        lat.sort()
        return {'done': done, 'mean_wait_s': round(sum(waits)/max(len(waits), 1), 3),
                'p95_latency_s': round(lat[int(0.95*len(lat))] if lat else -1, 2),
                'throughput_req_s': round(done/dur, 2)}
    res = {}
    for name in ('bf16', 'fp8'):
        for lam, tag in ((0.5, 'lam0.5'), (2.0, 'lam2'), (6.0, 'lam6')):
            res[f'{name}_{tag}'] = simulate(name, lam)
            hb(f'sched {name} {tag}: {res[f"{name}_{tag}"]}')
        res[f'{name}_burst'] = simulate(name, 2.0, burst=True)
        res[f'{name}_largest_batch'] = simulate(name, 2.0, policy='largest_batch')
        res[f'{name}_priority'] = simulate(name, 2.0, policy='priority')
    CK['sched'] = res; save()

# ---------- leg D: misc dynamics ----------
if 'misc' not in CK:
    res = {}
    # chunked prefill error (#1634)
    for ch in (None, 512, 256, 128):
        res[f'chunk_{ch}'] = round(loss_of(PM, linf, 'bf16', chunk=ch), 4)
        hb(f'chunk {ch}: fp8 loss {res[f"chunk_{ch}"]}')
    res['chunk_bf16_ref'] = round(loss_of(M, linb), 4)
    # activation-quant add-on (#1633): weights-only FP8 = dequantised weights in bf16 linears
    MDQ = {'emb': M['emb'], 'head': None, 'lnf': M['lnf'], 'd': D, 'nl': NL, 'blocks': []}
    def deq(pw):
        return (pw['q'].float()*pw['s']).to(torch.bfloat16)
    MDQ['head'] = deq(PM['head'])
    for i, b in enumerate(PM['blocks']):
        nb = {}
        for k, v in b.items():
            nb[k] = deq(v) if isinstance(v, dict) else v
        MDQ['blocks'].append(nb)
    res['loss_bf16'] = round(loss_of(M, linb), 4)
    res['loss_wonly_fp8'] = round(loss_of(MDQ, linb), 4)
    res['loss_wact_fp8'] = round(loss_of(PM, linf), 4)
    hb(f"actq: bf16 {res['loss_bf16']} wonly {res['loss_wonly_fp8']} wact {res['loss_wact_fp8']}")
    # requantise identity (#1665): torch pack vs numpy bulk quantiser codes
    import numpy as np
    try:
        import types as _t
        _m = _t.ModuleType('fp8bulk_embed')
        exec('"""Vectorised numpy FP8 quantiser mirroring harness/fp8ref.py semantics exactly.\nBuild a magnitude table (values as float64 - all FP8 values are exactly\nrepresentable in float64) and quantise with RNE + fp8ref\'s top-of-range rules."""\nimport numpy as np\n\ndef build_table(ebits, mbits, bias, specials):\n    """Returns (vals float64[K], codes uint8[K]) ascending magnitudes, sign bit 0."""\n    emax_field = (1 << ebits) - 1\n    vals, codes = [], []\n    for c in range(128):\n        e = (c >> mbits) & emax_field\n        m = c & ((1 << mbits) - 1)\n        if e == emax_field:\n            if specials == \'ieee\':\n                continue  # inf/nan not in magnitude table\n            else:\n                if m == (1 << mbits) - 1:\n                    continue  # fn nan\n                v = (1.0 + m / (1 << mbits)) * 2.0 ** (e - bias)\n        elif e == 0:\n            v = (m / (1 << mbits)) * 2.0 ** (1 - bias)\n        else:\n            v = (1.0 + m / (1 << mbits)) * 2.0 ** (e - bias)\n        vals.append(v); codes.append(c)\n    return np.array(vals), np.array(codes, dtype=np.uint8)\n\nclass BulkFP8:\n    def __init__(self, name, ebits, mbits, bias, specials):\n        self.name, self.mbits, self.specials = name, mbits, specials\n        self.vals, self.codes = build_table(ebits, mbits, bias, specials)\n        self.max_finite = self.vals[-1]\n        self.top_step = self.vals[-1] - self.vals[-2]\n        self.top_mid = self.vals[-1] + self.top_step / 2\n        self.top_mantissa = int(self.codes[-1]) & ((1 << mbits) - 1)\n        self.inf_code = ((1 << ebits) - 1) << mbits\n\n    def quantize_mag(self, x):\n        """x: float64 array >= 0. Returns (codes uint8 (sign0), dequant float64, kind uint8)\n        kind: 0 finite, 1 inf (ieee overflow)."""\n        v, c = self.vals, self.codes\n        idx = np.searchsorted(v, x, side=\'left\')\n        idx_c = np.minimum(idx, len(v) - 1)\n        exact = (idx < len(v)) & (v[idx_c] == x)\n        # bracket for non-exact, non-overflow\n        hi_i = np.minimum(idx, len(v) - 1)\n        lo_i = np.maximum(idx - 1, 0)\n        d_lo = x - v[lo_i]\n        d_hi = v[hi_i] - x\n        choose_hi = d_hi < d_lo\n        tie = d_lo == d_hi\n        lo_mantissa = (c[lo_i] & ((1 << self.mbits) - 1))\n        choose_hi = choose_hi | (tie & ((lo_mantissa % 2) == 1))\n        pick = np.where(choose_hi, hi_i, lo_i)\n        codes = c[pick].copy()\n        deq = v[pick].copy()\n        kind = np.zeros(x.shape, dtype=np.uint8)\n        # overflow region: x > max_finite handled by bracket vs top rule\n        over = x > self.max_finite\n        if np.any(over):\n            xo = x[over]\n            sat = xo < self.top_mid\n            tie_top = xo == self.top_mid\n            if self.specials == \'ieee\':\n                # below mid -> max finite; at mid -> max finite if top mantissa even else inf;\n                # above mid -> inf\n                # fp8ref semantics: a top-midpoint tie lands on max finite for BOTH\n                # parities (its \'overflow-tie\' kind still returns the max code);\n                # only strictly-above-midpoint overflows to Inf.\n                is_inf = xo > self.top_mid\n                co = np.where(is_inf, self.inf_code, int(c[-1])).astype(np.uint8)\n                do = np.where(is_inf, np.inf, self.max_finite)\n                ko = is_inf.astype(np.uint8)\n            else:\n                co = np.full(xo.shape, int(c[-1]), dtype=np.uint8)\n                do = np.full(xo.shape, self.max_finite)\n                ko = np.zeros(xo.shape, dtype=np.uint8)\n            codes[over] = co; deq[over] = do; kind[over] = ko\n        codes = np.where(exact, c[idx_c], codes)\n        deq = np.where(exact, v[idx_c], deq)\n        return codes, deq, kind\n\n    def quantize(self, x):\n        """Signed float64 array -> (byte codes uint8, dequant float64, kind uint8)."""\n        sign = (x < 0) | ((x == 0) & np.signbit(x))\n        codes, deq, kind = self.quantize_mag(np.abs(x))\n        codes = np.where(sign, codes | 0x80, codes).astype(np.uint8)\n        deq = np.where(sign, -deq, deq)\n        # negative zero input: fp8ref returns code 0 for x==0 regardless of sign\n        codes = np.where(x == 0, 0, codes)\n        deq = np.where(x == 0, 0.0, deq)\n        return codes, deq, kind\n\nE4M3FN_B = BulkFP8(\'E4M3FN\', 4, 3, 7, \'fn\')\nE4M3STD_B = BulkFP8(\'E4M3-STD\', 4, 3, 7, \'ieee\')\nE5M2_B = BulkFP8(\'E5M2\', 5, 2, 15, \'ieee\')\n', _m.__dict__)
        E4M3FN_B = _m.E4M3FN_B
        w = M['blocks'][0]['w1'][:64, :64].float().cpu().numpy().astype(np.float64)
        s = np.abs(w).max()/448.0
        codes_np = E4M3FN_B.quantize(w/s)[0]
        codes_t = (torch.tensor(w)/float(s)).to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy()
        res['requant_code_agree'] = round(float((codes_np == codes_t).mean()), 4)
    except Exception as e:
        res['requant_code_agree'] = f'ERR {e}'
    hb(f"requant agree: {res['requant_code_agree']}")
    # static-scale calibration (#1666/#1667): static per-tensor act scales fitted on two corpora
    def static_lin_factory(scales):
        def lin(x, w):
            if isinstance(w, dict):
                shp = x.shape
                xf = x.float().reshape(-1, shp[-1])
                sa = scales['act']
                qa = (xf/sa).clamp(-448, 448).to(torch.float8_e4m3fn)
                out = torch._scaled_mm(qa, w['bt'], scale_a=torch.tensor(sa, device=DEV, dtype=torch.float32), scale_b=w['s'], out_dtype=torch.bfloat16)
                return out.reshape(*shp[:-1], w['shape'][1])
            return x @ w
        return lin
    def fit_scale(model, data):
        mx = 0.0
        with torch.no_grad():
            for s in range(0, 32, 16):
                ids = data[s:s+16].to(DEV)
                x = model['emb'][ids]
                mx = max(mx, x.float().abs().max().item())
        return mx/448.0
    code_like = (corpus % 97)  # concentrated low-id tokens ~ code-ish fixture
    prose_scale = fit_scale(M, corpus); code_scale = fit_scale(M, code_like)
    res['scale_prose'] = prose_scale; res['scale_code'] = code_scale
    for nm, sc in (('prose', prose_scale), ('code', code_scale)):
        lin_s = static_lin_factory({'act': sc})
        res[f'static_{nm}_on_prose'] = round(loss_of(PM, lin_s, 'bf16', data=corpus), 4)
        res[f'static_{nm}_on_code'] = round(loss_of(PM, lin_s, 'bf16', data=code_like), 4)
        hb(f'static {nm} scale: on prose {res[f"static_{nm}_on_prose"]} on code {res[f"static_{nm}_on_code"]}')
    # flash vs math attention benefit (#1682): time full prefill with SDPA path vs manual path, bf16 weights
    def fwd_sdpa(m, ids):
        x = m['emb'][ids]
        for b in m['blocks']:
            h = ln(x, b['ln1'])
            q = (h @ b['wq']).view(-1, ids.shape[1], NH, HD).transpose(1, 2)
            k = (h @ b['wk']).view(-1, ids.shape[1], NH, HD).transpose(1, 2)
            v = (h @ b['wv']).view(-1, ids.shape[1], NH, HD).transpose(1, 2)
            o = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + o.transpose(1, 2).reshape(-1, ids.shape[1], D) @ b['wo']
            h = ln(x, b['ln2'])
            x = x + gelu(h @ b['w1']) @ b['w2']
        return x
    ids = torch.randint(0, V, (4, 1024), device=DEV)
    with torch.no_grad():
        for nm, fn in (('manual', lambda: forward(M, ids, linb)), ('sdpa', lambda: fwd_sdpa(M, ids))):
            fn(); torch.cuda.synchronize(); s = time.time()
            for _ in range(10): fn()
            torch.cuda.synchronize()
            res[f'prefill_{nm}_ms'] = round((time.time()-s)/10*1000, 1)
    hb(f"flash: manual {res['prefill_manual_ms']} ms sdpa {res['prefill_sdpa_ms']} ms")
    # retrieval / rerank toys (#1685/#1686)
    emb = M['emb'].float()
    embq = (emb/ (emb.abs().max()/448.0)).to(torch.float8_e4m3fn).float()*(emb.abs().max()/448.0)
    gg = torch.Generator().manual_seed(13)
    docs = torch.randint(0, V, (256, 24), generator=gg)
    docv = emb[docs].mean(1); docvq = embq[docs].mean(1)
    qs = torch.randint(0, 256, (32,), generator=gg)
    agree10 = 0; ranks = []
    for qi in qs:
        q = docv[qi]
        s1 = docv @ q; s2 = docvq @ (embq[docs].mean(1)[qi])
        top1 = s1.topk(11).indices.tolist(); top2 = s2.topk(11).indices.tolist()
        agree10 += len(set(top1) & set(top2))/11
        def rk(a):
            return a.argsort().argsort().float()
        r1 = rk(s1); r2 = rk(s2)
        ranks.append(float(((r1-r1.mean())*(r2-r2.mean())).sum()/((r1-r1.mean()).norm()*(r2-r2.mean()).norm())))
    res['retrieval_top10_overlap'] = round(agree10/32, 3)
    res['rerank_spearman'] = round(float(sum(ranks)/len(ranks)), 4)
    hb(f"retrieval overlap {res['retrieval_top10_overlap']} spearman {res['rerank_spearman']}")
    CK['misc'] = res; save()

# ---------- leg E: routing, load/swap, drift, restart ----------
if 'misc2' not in CK:
    res = {}
    # precision routing (#1656/#1657): difficulty = bf16 entropy of next-token dist
    with torch.no_grad():
        ids = corpus[:32].to(DEV)
        lg, _ = forward(M, ids[:, :-1], linb)
        ent = -(torch.softmax(lg.float(), -1)*torch.log_softmax(lg.float(), -1)).sum(-1).mean(1)
        order = ent.argsort()
        hard = ids[order[16:]]; easy = ids[order[:16]]
        res['loss_all_bf16'] = round(loss_of(M, linb, data=corpus[:32].cpu()), 4)
        res['loss_all_fp8'] = round(loss_of(PM, linf, data=corpus[:32].cpu()), 4)
        le = loss_of(PM, linf, data=easy.cpu()); lh = loss_of(M, linb, data=hard.cpu())
        res['loss_routed'] = round((le+lh)/2, 4)
        res['entropy_easy'] = round(ent[order[:16]].mean().item(), 3); res['entropy_hard'] = round(ent[order[16:]].mean().item(), 3)
    hb(f"routing: all-bf16 {res['loss_all_bf16']} all-fp8 {res['loss_all_fp8']} routed {res['loss_routed']}")
    # load/swap (#1622/#1623/#1624/#1664): write blobs, time reads
    import numpy as np
    tmp = os.path.expanduser('~/fp8codegen/blobs'); os.makedirs(tmp, exist_ok=True)
    rng = np.random.default_rng(1)
    for nm, dt, nb in (('bf16', np.float16, 300_000_000), ('fp8', np.uint8, 300_000_000)):
        path = f'{tmp}/{nm}.bin'
        if not os.path.exists(path):
            with open(path, 'wb') as f:
                left = nb
                while left > 0:
                    c = min(left, 1 << 24)
                    f.write(rng.random(c, dtype=np.float32).astype(dt).tobytes()); left -= c
        s = time.time(); tot = 0
        with open(path, 'rb') as f:
            while True:
                b = f.read(1 << 26)
                if not b: break
                tot += len(b)
        res[f'load_{nm}_s'] = round(time.time()-s, 2); res[f'load_{nm}_GB'] = round(tot/1e9, 2)
        hb(f'load {nm}: {res[f"load_{nm}_s"]} s for {res[f"load_{nm}_GB"]} GB')
    # uptime drift (#1676): repeated probe through the fp8 engine over a varied stream
    probe = corpus[:1, :64].to(DEV)
    with torch.no_grad():
        ref, _ = forward(PM, probe, linf)
        drift = 0.0
        for i in range(40):
            _ = forward(PM, corpus[i % 64:(i % 64)+1, :64].to(DEV) if False else corpus[(i % 63):(i % 63)+1, :64].to(DEV), linf)
            cur, _ = forward(PM, probe, linf)
            drift = max(drift, (cur.float()-ref.float()).abs().max().item())
        res['uptime_probe_max_drift'] = drift
    hb(f'uptime drift: {drift}')
    CK['misc2'] = res; save()
print('RESULT ' + json.dumps({k: list(v)[:8] if isinstance(v, dict) else v for k, v in CK.items()}, default=str)[:1400], flush=True)
hb('DONE')

# ---------- leg F: prefix sharing + mixed sampling batch ----------
if 'prefix' not in CK:
    res = {}
    gg = torch.Generator().manual_seed(21)
    prefix = torch.randint(0, V, (1, 512), generator=gg)
    sufA = torch.randint(0, V, (1, 256), generator=gg)
    sufB = torch.randint(0, V, (1, 256), generator=gg)
    def seq_loss(model, lin, kv_prec, ids):
        with torch.no_grad():
            lg, _ = forward(model, ids.to(DEV), lin, kv_prec)
            tgt = ids.to(DEV)
            return torch.nn.functional.cross_entropy(lg[:, :-1].float().reshape(-1, V), tgt[:, 1:].reshape(-1)).item()
    for nm, (model, lin) in (('bf16', (M, linb)), ('fp8', (PM, linf))):
        for kvp in ('bf16', 'fp8'):
            la = seq_loss(model, lin, kvp, torch.cat([prefix, sufA], 1))
            lb = seq_loss(model, lin, kvp, torch.cat([prefix, sufB], 1))
            res[f'{nm}_{kvp}kv_sufA'] = round(la, 4); res[f'{nm}_{kvp}kv_sufB'] = round(lb, 4)
        hb(f'prefix {nm}: {res}')
    CK['prefix'] = res; save()
if 'mixedbatch' not in CK:
    res = {}
    rows = corpus[:4, :96].to(DEV)
    def gen_rows(model, lin, rows, modes, n=48, seed=5):
        torch.manual_seed(seed)
        B = rows.shape[0]
        _, kvs = forward(model, rows, lin)
        cur = rows[:, -1:]
        outs = [[] for _ in range(B)]
        with torch.no_grad():
            for _ in range(n):
                lg, kvs = forward(model, cur, lin, 'bf16', kvs)
                nxt = []
                for bi in range(B):
                    if modes[bi] == 'greedy':
                        t = lg[bi, -1].argmax(-1, keepdim=True)
                    else:
                        t = torch.multinomial(torch.softmax(lg[bi, -1].float()/0.8, -1), 1)
                    nxt.append(t); outs[bi].append(int(t.item()))
                cur = torch.stack(nxt, 0)
        return outs
    solo = gen_rows(M, linb, rows[:1], ['greedy'])[0]
    mixed = gen_rows(M, linb, rows, ['greedy', 'sampled', 'greedy', 'sampled'])
    res['greedy_row_matches_solo_in_mixed_batch'] = (mixed[0] == solo)
    solo3 = gen_rows(M, linb, rows[2:3], ['greedy'])[0]
    res['greedy_row3_matches_solo'] = (mixed[2] == solo3)
    CK['mixedbatch'] = res; save()
print('RESULT2 ' + json.dumps({k: list(v)[:6] if isinstance(v, dict) else v for k, v in CK.items()}, default=str)[:800], flush=True)
hb('DONE2')
