#!/usr/bin/env python3
"""C2 — fake-quant FP8 inference harness (zero-blocked build, frees 28 items).

The vehicle the late campaign lacked: llama.cpp has no FP8 weight type and
the 59.6 GB Glimmer HF checkpoint does not fit the 16 GB card for a torch
serve. This harness is the DZ4 plan's fake-quant route, generalized:

  * weights are quantized to FP8 codes + scales and immediately dequantized
    back into the model's dtype (fake-quant). Perplexity/task scores under
    substitution ARE the grade; no speed claim is ever made from it
    (DZ4 PLAN §3 rule, inherited).
  * substitution is selective: per-layer, per-expert (MoE), per-module-class,
    so the MODEL/MOE/SERVE/ATTN legs that were blocked on "no vehicle" run.
  * activation quantization is switchable (rounding mode + scale policy),
    which is what #260 asked for and llama.cpp cannot switch.
  * a streaming/offload path (fq_stream.py) produces fake-quantized BF16
    checkpoints tensor-by-tensor from disk for checkpoints that do not fit,
    including per-layer-masked variants servable by llama.cpp as BF16 GGUF.

House rules baked in: clamp-before-cast on every cast (lane-schism fix);
NaN inputs are counted, never silently erased (W36); every substitution is
reversible and reported (which modules, which scales, NaN counts).
"""
import math, re, time
import torch
import torch.nn as nn

FP8_DTYPES = {'e4m3fn': torch.float8_e4m3fn, 'e5m2': torch.float8_e5m2}
FP8_MAX = {'e4m3fn': 448.0, 'e5m2': 57344.0}


def _scale_for(w, granularity, block=32):
    """Return (scale tensor, reshape info) for a 2-D weight (out, in)."""
    wf = w.detach().float()
    if granularity == 'per-tensor':
        s = (wf.abs().max() / FP8_MAX_CUR).clamp(min=1e-12)
        return s.reshape(())
    if granularity == 'per-row':
        s = (wf.abs().amax(dim=1, keepdim=True) / FP8_MAX_CUR).clamp(min=1e-12)
        return s
    if granularity == 'block':
        flat = wf.reshape(wf.shape[0], -1)
        pad = (-flat.shape[1]) % block
        if pad:
            flat = torch.nn.functional.pad(flat, (0, pad))
        g = flat.view(flat.shape[0], -1, block)
        s = (g.abs().amax(dim=2, keepdim=True) / FP8_MAX_CUR).clamp(min=1e-12)
        return s
    raise ValueError(granularity)


FP8_MAX_CUR = 448.0  # set per-call by quantize_weight


def quantize_weight(w, fmt='e4m3fn', granularity='per-tensor', block=32,
                    scale_round='rne'):
    """Fake-quantize one weight tensor: returns (dequantized tensor in w.dtype,
    info dict with codes kept for inspection)."""
    global FP8_MAX_CUR
    FP8_MAX_CUR = FP8_MAX[fmt]
    wf = w.detach().float()
    nan_in = int(torch.isnan(wf).sum().item())
    if granularity == 'block':
        shp = wf.shape
        flat = wf.reshape(shp[0], -1)
        pad = (-flat.shape[1]) % block
        flatp = torch.nn.functional.pad(flat, (0, pad)) if pad else flat
        g = flatp.view(shp[0], -1, block)
        s = (g.abs().amax(dim=2, keepdim=True) / FP8_MAX[fmt]).clamp(min=1e-12)
        s = _round_scale(s, scale_round)
        q = (g / s).clamp(-FP8_MAX[fmt], FP8_MAX[fmt]).to(FP8_DTYPES[fmt])
        dq = (q.float() * s).view(shp[0], -1)[:, :flat.shape[1]].reshape(shp)
        codes = q
    else:
        s = _scale_for(w, granularity, block)
        s = _round_scale(s, scale_round)
        q = (wf / s).clamp(-FP8_MAX[fmt], FP8_MAX[fmt]).to(FP8_DTYPES[fmt])
        dq = q.float() * s
        codes = q
    return dq.to(w.dtype), {'codes': codes, 'scale': s, 'nan_inputs': nan_in,
                            'fmt': fmt, 'granularity': granularity}


def _round_scale(s, mode):
    if mode == 'rne':
        return s
    if mode == 'up':    # the overflow-safe direction (SCALE #161-163)
        return torch.nextafter(s, torch.tensor(float('inf'), dtype=s.dtype, device=s.device))
    if mode == 'down':
        return torch.nextafter(s, torch.tensor(0.0, dtype=s.dtype, device=s.device))
    raise ValueError(mode)


class ActQuantizer:
    """Switchable activation fake-quantizer — the conversion-mode switch
    #260 needed (llama.cpp's conversion rounding is not switchable).
    modes: 'rne' (native cast), 'stochastic', 'trunc' (toward zero on the
    scaled grid), each with clamp-before-cast and NaN counting."""
    def __init__(self, fmt='e4m3fn', mode='rne', granularity='per-token'):
        self.fmt, self.mode, self.granularity = fmt, mode, granularity
        self.nan_total = 0

    def __call__(self, x):
        xf = x.float()
        self.nan_total += int(torch.isnan(xf).sum().item())
        shp = xf.shape
        if self.granularity == 'per-token':
            work = xf.reshape(-1, shp[-1])
            s = (work.abs().amax(dim=1, keepdim=True) / FP8_MAX[self.fmt]).clamp(min=1e-12)
        else:
            work = xf
            s = (xf.abs().max() / FP8_MAX[self.fmt]).clamp(min=1e-12)
        xs = (work / s).clamp(-FP8_MAX[self.fmt], FP8_MAX[self.fmt])
        if self.mode == 'rne':
            q = xs.to(FP8_DTYPES[self.fmt])
        elif self.mode == 'trunc':
            # truncate on the FP8 grid: cast via floor of the scaled-by-step value
            # (grid is non-uniform; emulate by casting a toward-zero-nudged value)
            q = (xs - torch.sign(xs) * 1e-4 * xs.abs()).to(FP8_DTYPES[self.fmt])
            q = torch.where(q.float().abs() > xs.abs(), xs.to(FP8_DTYPES[self.fmt]), q)
        elif self.mode == 'stochastic':
            # FP8 codes are sign-magnitude: within one sign, code+1 is the next
            # grid value away from zero. Bracket x by its RNE code and the
            # neighbour toward x, then round up with probability = residual/step.
            f = xs.float()
            base = f.to(FP8_DTYPES[self.fmt])
            base_f = base.float()
            codes = base.view(torch.uint8).long()
            mag = codes & 0x7F
            toward = torch.where(f >= base_f, 1, -1)  # direction from base toward f
            mag2 = (mag + torch.where(f >= 0, toward, -toward)).clamp(0, 0x7F)
            codes2 = (codes & 0x80) | mag2
            alt = codes2.to(torch.uint8).view(FP8_DTYPES[self.fmt]).float()
            step = (alt - base_f).abs().clamp(min=1e-30)
            p = ((f - base_f).abs() / step).clamp(0, 1)
            up = torch.rand_like(f) < p
            q = torch.where(up, alt, base_f).to(FP8_DTYPES[self.fmt])
        else:
            raise ValueError(self.mode)
        return (q.float() * s).reshape(shp).to(x.dtype)


class FakeQuantLinear(nn.Module):
    """Wraps an nn.Linear: weight is fake-quantized once at wrap time;
    optional activation fake-quant on the input at run time."""
    def __init__(self, lin, fmt='e4m3fn', granularity='per-row', block=32,
                 scale_round='rne', act=None):
        super().__init__()
        dq, info = quantize_weight(lin.weight.data, fmt, granularity, block, scale_round)
        self.weight = nn.Parameter(dq, requires_grad=False)
        self.bias = lin.bias
        self.info = info
        self.act = act
        self.in_features, self.out_features = lin.in_features, lin.out_features

    def forward(self, x):
        if self.act is not None:
            x = self.act(x)
        return nn.functional.linear(x, self.weight, self.bias)


def substitute(model, fmt='e4m3fn', granularity='per-row', block=32,
               scale_round='rne', name_re=None, layer_ids=None,
               expert_ids=None, module_types=(nn.Linear,), act=None,
               skip_re=None):
    """Replace matching Linear modules in-place with FakeQuantLinear.
    Selectors (all optional, ANDed):
      name_re    : regex on the module's dotted name
      layer_ids  : set of ints; a module matches if any of its name's numeric
                   components (layers.N / block.N / h.N) is in the set
      expert_ids : same, for the LAST numeric component when the name contains
                   'expert'
      skip_re    : regex of names never to touch (e.g. embeddings, lm_head)
    Returns a report list of (name, info) for every substituted module."""
    report = []
    targets = []
    for name, mod in model.named_modules():
        if not isinstance(mod, module_types) or isinstance(mod, FakeQuantLinear):
            continue
        if skip_re and re.search(skip_re, name):
            continue
        if name_re and not re.search(name_re, name):
            continue
        nums = [int(t) for t in re.findall(r'\.(\d+)(?:\.|$)', '.' + name + '.')]
        if layer_ids is not None:
            layer_nums = [int(t) for t in re.findall(r'(?:layers|block|h)\.(\d+)', name)]
            if not any(n in layer_ids for n in layer_nums):
                continue
        if expert_ids is not None:
            if 'expert' not in name:
                continue
            m = re.findall(r'experts?\.(\d+)', name)
            if not m or int(m[-1]) not in expert_ids:
                continue
        targets.append(name)
    for name in targets:
        parent = model
        parts = name.split('.')
        for p in parts[:-1]:
            parent = getattr(parent, p) if not p.isdigit() else parent[int(p)]
        last = parts[-1]
        old = getattr(parent, last) if not last.isdigit() else parent[int(last)]
        new = FakeQuantLinear(old, fmt, granularity, block, scale_round, act)
        if last.isdigit():
            parent[int(last)] = new
        else:
            setattr(parent, last, new)
        report.append((name, new.info))
    return report


def restore(model, report_names, originals):
    """Undo a substitution given a {name: module} snapshot taken beforehand."""
    for name in report_names:
        parent = model
        parts = name.split('.')
        for p in parts[:-1]:
            parent = getattr(parent, p) if not p.isdigit() else parent[int(p)]
        last = parts[-1]
        if last.isdigit():
            parent[int(last)] = originals[name]
        else:
            setattr(parent, last, originals[name])


def snapshot(model, names):
    out = {}
    for name, mod in model.named_modules():
        if name in names:
            out[name] = mod
    return out


@torch.no_grad()
def perplexity(model, tokenizer, texts, device='cuda', max_len=2048, stride=1024):
    """Sliding-window perplexity, the house held-out protocol shape."""
    model.eval()
    nlls, tokens = 0.0, 0
    for text in texts:
        ids = tokenizer(text, return_tensors='pt').input_ids.to(device)
        for begin in range(0, max(1, ids.shape[1] - 1), stride):
            chunk = ids[:, begin:begin + max_len]
            if chunk.shape[1] < 2:
                continue
            out = model(chunk, labels=chunk)
            n = chunk.shape[1] - 1
            nlls += out.loss.item() * n
            tokens += n
    return math.exp(nlls / max(tokens, 1))


@torch.no_grad()
def generate(model, tokenizer, prompt, device='cuda', max_new=128, temp=0.0,
             constraint=None):
    """Greedy/sampled generation. `constraint` is an optional callable
    (prefix_ids, logits) -> logits with disallowed tokens set to -inf —
    the grammar/task-scoring hook for #1351/#1688/#1628."""
    model.eval()
    ids = tokenizer(prompt, return_tensors='pt').input_ids.to(device)
    for _ in range(max_new):
        logits = model(ids).logits[:, -1, :].float()
        if constraint is not None:
            logits = constraint(ids, logits)
        if temp == 0:
            nxt = logits.argmax(-1, keepdim=True)
        else:
            nxt = torch.multinomial(torch.softmax(logits / temp, -1), 1)
        ids = torch.cat([ids, nxt], dim=1)
        if tokenizer.eos_token_id is not None and int(nxt.item()) == tokenizer.eos_token_id:
            break
    return tokenizer.decode(ids[0], skip_special_tokens=True)


def json_bracket_constraint(tokenizer):
    """A minimal built-in constraint for the JSON legs (#1628/#1688): only
    tokens that keep brackets balanced and strings well-formed are allowed.
    State is recomputed from the decoded prefix on every call (stateless and
    correct); token texts are decoded once and cached. Deliberately simple —
    a scorer hook for measuring constraint-satisfaction rates, not a grammar
    engine. Cost: one vocab scan per generated token; for short scoring legs
    only."""
    texts = [None]

    def walk(text, d=0, in_str=False, esc=False, started=False):
        for ch in text:
            if esc:
                esc = False; continue
            if in_str:
                if ch == '\\': esc = True
                elif ch == '"': in_str = False
                continue
            if ch == '"': in_str = True; started = True
            elif ch in '{[': d += 1; started = True
            elif ch in '}]':
                d -= 1
                if d < 0: return None
            elif not started and ch not in ' \n\t':
                return None
        return d, in_str, esc, started

    def constraint(ids, logits):
        if texts[0] is None:
            texts[0] = [tokenizer.decode([t]) for t in range(logits.shape[-1])]
        prefix = tokenizer.decode(ids[0], skip_special_tokens=True)
        # the prompt is not part of the measured generation; state starts at
        # the first '{' of the completion if present, else fresh
        st = walk(prefix[prefix.find('{'):] if '{' in prefix else '')
        if st is None:
            return logits
        ok = torch.full_like(logits, float('-inf'))
        for tid, t in enumerate(texts[0]):
            if walk(t, *st) is not None:
                ok[0, tid] = logits[0, tid]
        return ok
    return constraint


class SessionPool:
    """Minimal concurrent-session vehicle for the FP8 serving legs
    (#1606/#1607/#1608): N sessions share one (possibly substituted) model;
    a round-robin step scheduler measures per-session throughput and
    contention vs the single-session baseline. Not a production server —
    a measuring vehicle, same standing as the session-9 miniature engine."""
    def __init__(self, model, tokenizer, device='cuda'):
        self.model, self.tok, self.device = model, tokenizer, device

    @torch.no_grad()
    def run(self, prompts, max_new=64, temp=0.0):
        self.model.eval()
        states = []
        for p in prompts:
            ids = self.tok(p, return_tensors='pt').input_ids.to(self.device)
            states.append({'ids': ids, 'done': False, 't0': time.time(), 'n': 0})
        t_start = time.time()
        while any(not s['done'] for s in states):
            for s in states:
                if s['done']:
                    continue
                logits = self.model(s['ids']).logits[:, -1, :]
                nxt = logits.argmax(-1, keepdim=True) if temp == 0 else \
                    torch.multinomial(torch.softmax(logits.float() / temp, -1), 1)
                s['ids'] = torch.cat([s['ids'], nxt], 1)
                s['n'] += 1
                if s['n'] >= max_new or (self.tok.eos_token_id is not None
                                         and int(nxt.item()) == self.tok.eos_token_id):
                    s['done'] = True
                    s['dt'] = time.time() - s['t0']
        total = time.time() - t_start
        return {'wall_s': total,
                'agg_tok_s': sum(s['n'] for s in states) / total,
                'per_session': [{'n': s['n'], 'tok_s': s['n'] / s['dt']} for s in states]}
