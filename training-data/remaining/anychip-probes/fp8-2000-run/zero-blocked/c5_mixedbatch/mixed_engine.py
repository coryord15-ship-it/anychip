#!/usr/bin/env python3
"""C5 — mixed-precision batch in the miniature engine (zero-blocked build,
frees #1604).

#1604: "Under continuous batching, do BF16 requests suffer when FP8 requests
share the engine?" No engine on the box ran a mixed-precision batch. This
extension of the session-9 miniature engine does: request slots carry a
precision tag; each decode step groups live slots by precision and runs
each group through its own lane (BF16 weights / FP8 weights via native
_scaled_mm, the session-9 pack), so BF16-slot latency can be measured with
and without FP8 neighbours in the same engine, same step loop.

Self-contained (model + lanes copied in miniature from serve_torch1.py so
the build does not depend on session files). Random-weight measuring
vehicle, same standing as the session-9 engine.
"""
import math, time
import torch

V, D, NL, NH, FF = 2048, 512, 8, 8, 2048
HD = D // NH


def make_model(seed=7, nl=NL, d=D):
    g = torch.Generator().manual_seed(seed)
    m = {'emb': torch.randn(V, d, generator=g) * 0.05, 'blocks': [],
         'lnf': (torch.ones(d), torch.zeros(d)),
         'head': torch.randn(d, V, generator=g) * 0.05, 'd': d, 'nl': nl}
    for _ in range(nl):
        m['blocks'].append({
            'ln1': (torch.ones(d), torch.zeros(d)), 'ln2': (torch.ones(d), torch.zeros(d)),
            'wq': torch.randn(d, d, generator=g) / math.sqrt(d),
            'wk': torch.randn(d, d, generator=g) / math.sqrt(d),
            'wv': torch.randn(d, d, generator=g) / math.sqrt(d),
            'wo': torch.randn(d, d, generator=g) / math.sqrt(d),
            'w1': torch.randn(d, FF, generator=g) / math.sqrt(d),
            'w2': torch.randn(FF, d, generator=g) / math.sqrt(FF)})
    return m


def to_dev(m, dev):
    f = lambda t: t.to(dev, torch.bfloat16)
    m2 = {'emb': f(m['emb']), 'head': f(m['head']),
          'lnf': (f(m['lnf'][0]), f(m['lnf'][1])), 'd': m['d'], 'nl': m['nl'], 'blocks': []}
    for b in m['blocks']:
        m2['blocks'].append({k: (f(v[0]), f(v[1])) if isinstance(v, tuple) else f(v)
                             for k, v in b.items()})
    return m2


def pack_w(w_bf):
    wf = w_bf.float()
    s = (wf.abs().max() / 448.0).clamp(min=1e-12)
    q = (wf / s).to(torch.float8_e4m3fn)
    return {'q': q, 's': s, 'bt': q.t().contiguous().t(), 'shape': tuple(w_bf.shape)}


def pack_model(m):
    pm = {'emb': m['emb'], 'head': pack_w(m['head']), 'lnf': m['lnf'],
          'd': m['d'], 'nl': m['nl'], 'blocks': []}
    for b in m['blocks']:
        pm['blocks'].append({k: pack_w(v) if k.startswith('w') else v for k, v in b.items()})
    return pm


def _ln(x, prm):
    mu = x.float().mean(-1, keepdim=True)
    var = x.float().var(-1, unbiased=False, keepdim=True)
    return ((x.float() - mu) / torch.sqrt(var + 1e-5) * prm[0].float() + prm[1].float()).to(torch.bfloat16)


def _lin(x, w, prec):
    if prec == 'bf16':
        return x @ w
    shp = x.shape
    xf = x.float().reshape(-1, shp[-1])
    sa = (xf.abs().max() / 448.0).clamp(min=1e-12)
    qa = (xf / sa).to(torch.float8_e4m3fn)
    out = torch._scaled_mm(qa, w['bt'], scale_a=sa, scale_b=w['s'], out_dtype=torch.bfloat16)
    return out.reshape(*shp[:-1], w['shape'][1])


def forward(m, ids, prec, kvs=None):
    """ids: (B, T). Returns (logits, new_kvs). One precision per call —
    the engine groups slots so a call is always single-precision."""
    x = m['emb'][ids]
    newkvs = []
    for i, b in enumerate(m['blocks']):
        h = _ln(x, b['ln1'])
        q = _lin(h, b['wq'], prec).view(ids.shape[0], -1, NH, HD).transpose(1, 2)
        k = _lin(h, b['wk'], prec).view(ids.shape[0], -1, NH, HD).transpose(1, 2)
        v = _lin(h, b['wv'], prec).view(ids.shape[0], -1, NH, HD).transpose(1, 2)
        if kvs is not None:
            pk, pv = kvs[i]
            k = torch.cat([pk, k], 2); v = torch.cat([pv, v], 2)
        newkvs.append((k, v))
        sc = torch.matmul(q.float(), k.float().transpose(-1, -2)) / math.sqrt(HD)
        if q.shape[2] > 1 or (kvs is not None and k.shape[2] > 1):
            S, T = k.shape[2], q.shape[2]
            mask = torch.triu(torch.full((T, S), float('-inf'), device=x.device), S - T + 1)
            sc = sc + mask
        o = torch.matmul(torch.softmax(sc, -1), v.float()).to(torch.bfloat16)
        o = o.transpose(1, 2).reshape(ids.shape[0], -1, m['d'])
        x = x + _lin(o, b['wo'], prec)
        h = _ln(x, b['ln2'])
        x = x + _lin(torch.nn.functional.gelu(_lin(h, b['w1'], prec).float()).to(torch.bfloat16),
                     b['w2'], prec)
    h = _ln(x, m['lnf'])
    return _lin(h, m['head'], prec) if prec == 'fp8' else h @ m['head'], newkvs


class MixedEngine:
    """Lockstep continuous batching with per-slot precision. Slots in the
    same precision group share one forward per step (their KVs batch);
    groups run sequentially inside the step — that sequencing IS the
    shared-engine interference #1604 measures."""
    def __init__(self, model_bf16, model_fp8, device):
        self.models = {'bf16': model_bf16, 'fp8': model_fp8}
        self.device = device

    @torch.no_grad()
    def run_batch(self, requests, steps=16, prompt_len=24, seed=11):
        """requests: list of (precision, prompt_len_override|None).
        Returns per-precision mean step latency (ms) and total wall."""
        g = torch.Generator().manual_seed(seed)
        slots = []
        for prec, plen in requests:
            plen = plen or prompt_len
            ids = torch.randint(0, V, (1, plen), generator=g).to(self.device)
            logits, kvs = forward(self.models[prec], ids, prec)
            slots.append({'prec': prec, 'kvs': kvs,
                          'cur': logits[:, -1].argmax(-1, keepdim=True),
                          'lat': []})
        t_wall = time.time()
        for _ in range(steps):
            for prec in ('bf16', 'fp8'):
                group = [s for s in slots if s['prec'] == prec]
                if not group:
                    continue
                cur = torch.cat([s['cur'] for s in group], 0)
                kvs = []
                for li in range(self.models[prec]['nl']):
                    kk = torch.cat([s['kvs'][li][0] for s in group], 0)
                    vv = torch.cat([s['kvs'][li][1] for s in group], 0)
                    kvs.append((kk, vv))
                if self.device == 'cuda':
                    torch.cuda.synchronize()
                t0 = time.time()
                logits, newkvs = forward(self.models[prec], cur, prec, kvs)
                if self.device == 'cuda':
                    torch.cuda.synchronize()
                dt = (time.time() - t0) * 1000.0
                for j, s in enumerate(group):
                    s['kvs'] = [(newkvs[li][0][j:j + 1], newkvs[li][1][j:j + 1])
                                for li in range(len(newkvs))]
                    s['cur'] = logits[j:j + 1, -1].argmax(-1, keepdim=True)
                    s['lat'].append(dt)
        wall = time.time() - t_wall
        out = {'wall_s': round(wall, 3)}
        for prec in ('bf16', 'fp8'):
            lats = [l for s in slots if s['prec'] == prec for l in s['lat']]
            if lats:
                out[f'{prec}_latency_ms'] = round(sum(lats) / len(lats), 3)
                out[f'{prec}_slots'] = sum(1 for s in slots if s['prec'] == prec)
        return out
