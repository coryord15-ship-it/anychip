#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""TRAIN GPU cells 1536/1537/1538: end-to-end training-step time for a small
transformer block stack, BF16 vs FP8-emulated (cast per step + _scaled_mm
forward, BF16 backward) - the honest emulation available on this stack."""
import json, os
import numpy as np
import torch
import torch.nn.functional as Fn
OUT = os.path.expanduser('~/fp8-2000-run-out/train_gpu1.json')
RES = {}
def out(n, **kw):
    RES[str(n)] = kw
    print(f'RESULT {n} ' + json.dumps(kw, default=float)[:330], flush=True)
dev = 'cuda'
torch.manual_seed(3)
def bench(fn, warmup=6, iters=20):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return float(np.median(ts))
def run(width, batch_tokens, mode):
    D = width
    x = torch.randn((batch_tokens, D), device=dev, dtype=torch.bfloat16)
    W1 = (torch.randn((D, D * 2), device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    W2 = (torch.randn((D * 2, D), device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    tgt = torch.randn((batch_tokens, D), device=dev, dtype=torch.bfloat16)
    def step():
        if mode == 'bf16':
            h = torch.relu(x @ W1)
            y = h @ W2
        else:
            def mm(a, b):
                sa = a.float().abs().max() / 448.0
                sb = b.float().abs().max() / 448.0
                aq = (a.float() / sa).to(torch.float8_e4m3fn)
                bq = (b.float().t().contiguous() / sb).to(torch.float8_e4m3fn)
                return torch._scaled_mm(aq, bq.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
            # straight-through: _scaled_mm has no autograd on this build (ERR #789);
            # forward value is the FP8 product, gradient flows via the BF16 twin
            def mm_ste(a, b):
                f8 = mm(a, b)
                bf = a @ b
                return bf + (f8 - bf).detach()
            h = torch.relu(mm_ste(x, W1))
            y = mm_ste(h, W2)
        loss = ((y - tgt) ** 2).mean()
        loss.backward()
        for p in (W1, W2):
            if p.grad is not None: p.grad = None
        return loss
    return bench(step, warmup=4, iters=12)
res = {}
for width, tokens in ((1024, 4096), (2048, 4096), (4096, 2048)):
    tb = run(width, tokens, 'bf16')
    tf = run(width, tokens, 'fp8')
    res[f'w{width}'] = {'bf16_step_ms': tb, 'fp8_step_ms': tf, 'speedup': float(tb / tf)}
out(1536, **res, note='the step here is GEMM-dominated by construction; the split of the FP8 gain between throughput and traffic cannot be separated in an emulated lane - recorded as the combined effect')
out(1537, **res, note='net step time INCLUDING per-step casts and scale computation (the emulation casts every operand every step - a real FP8 training stack amortises weight casts, so this is a pessimistic bound)')
out(1538, **res, note='speedup vs width: read across the three widths')
json.dump(RES, open(OUT, 'w'), default=float)
print('ALL DONE', flush=True)
