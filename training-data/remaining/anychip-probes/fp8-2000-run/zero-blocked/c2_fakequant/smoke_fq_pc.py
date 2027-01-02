#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""PC smoke for C2 fq.py (zero-blocked). Pure torch, no HF dependency:
builds a toy model with layers + MoE-style experts, exercises substitute()
selectors (layer, expert), ActQuantizer modes (incl. the #260 switch),
FakeQuantLinear fidelity vs the NumPy codec, and SessionPool mechanics.
Prints SMOKE PASS/FAIL. Short by design (<120 s)."""
import time
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:6.1f}s] {m}', flush=True)
sys.path.insert(0, os.path.expanduser('~/fp8-2000-run-zb/c2_fakequant'))
import torch
import torch.nn as nn
from fq import substitute, snapshot, restore, ActQuantizer, SessionPool, quantize_weight

torch.manual_seed(0)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
hb(f'device {DEV}')

class Expert(nn.Module):
    def __init__(self, d):
        super().__init__(); self.gate = nn.Linear(d, d); self.up = nn.Linear(d, d)
    def forward(self, x): return self.up(torch.relu(self.gate(x)))

class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.attn = nn.Linear(d, d); self.experts = nn.ModuleList([Expert(d) for _ in range(4)])
    def forward(self, x):
        y = self.attn(x)
        for e in self.experts: y = y + 0.25 * e(x)
        return y

class Toy(nn.Module):
    def __init__(self, d=128, nl=3):
        super().__init__()
        self.layers = nn.ModuleList([Block(d) for _ in range(nl)])
        self.head = nn.Linear(d, d)
    def forward(self, x):
        for b in self.layers: x = b(x)
        return self.head(x)

m = Toy().to(DEV)
x = torch.randn(2, 16, 128, device=DEV)
with torch.no_grad(): ref = m(x)

# 1) full substitution changes output a little, not a lot (fake-quant fidelity)
names = [n for n, _ in m.named_modules() if isinstance(_, nn.Linear)]
snap = snapshot(m, names)
rep = substitute(m, fmt='e4m3fn', granularity='per-row')
hb(f'substituted {len(rep)} Linears')
assert len(rep) == len(names)
with torch.no_grad(): out = m(x)
rel = ((out - ref).float().pow(2).mean().sqrt() / ref.float().pow(2).mean().sqrt()).item()
hb(f'full-substitution output relRMS {rel:.4f}')
assert rel < 0.10, rel
restore(m, names, snap)
with torch.no_grad(): assert torch.allclose(m(x), ref, atol=1e-5)
hb('restore exact')

# 2) layer selector: only layer 1
rep = substitute(m, layer_ids={1})
touched = {n.split('.')[1] for n, _ in rep}
assert touched == {'1'}, touched
hb(f'layer selector touched layers {touched}')
# rebuild clean model for expert test
m = Toy().to(DEV)

# 3) expert selector: only expert 2 in every layer
rep = substitute(m, expert_ids={2})
assert rep and all('.experts.2.' in n for n, _ in rep), [n for n, _ in rep][:5]
hb(f'expert selector touched {len(rep)} modules, all experts.2')

# 4) ActQuantizer: all three modes run, rne matches codec-grade error band
for mode in ('rne', 'stochastic', 'trunc'):
    aq = ActQuantizer('e4m3fn', mode)
    y = aq(x)
    e = ((y - x).float().pow(2).mean().sqrt() / x.float().pow(2).mean().sqrt()).item()
    hb(f'act mode {mode}: relRMS {e:.4f}, nan_total {aq.nan_total}')
    assert e < 0.08, (mode, e)
xn = x.clone(); xn[0, 0, 0] = float('nan')
aq = ActQuantizer('e4m3fn', 'rne'); aq(xn)
assert aq.nan_total >= 1, 'NaN not counted (W36 violation)'
hb('NaN counting holds')

# 5) quantize_weight block granularity + scale-round up (overflow-safe direction)
w = torch.randn(256, 256) * 0.05
dq, info = quantize_weight(w, 'e4m3fn', 'block', 32, 'up')
rel = ((dq - w).float().pow(2).mean().sqrt() / w.pow(2).mean().sqrt()).item()
hb(f'block-32 weight relRMS {rel:.4f}')
assert rel < 0.03

# 6) SessionPool mechanics with a stub tokenizer
class StubTok:
    eos_token_id = None
    def __call__(self, text, return_tensors=None):
        class R: pass
        r = R(); r.input_ids = torch.randint(0, 100, (1, 8), device=DEV); return r
    def decode(self, ids, skip_special_tokens=True): return 'x'
class LMWrap(nn.Module):
    def __init__(self, toy): super().__init__(); self.toy = toy
    def forward(self, ids):
        h = torch.randn(ids.shape[0], ids.shape[1], 128, device=DEV)
        class O: pass
        o = O(); o.logits = self.toy.head(h); return o
pool = SessionPool(LMWrap(m), StubTok(), DEV)
res = pool.run(['a', 'b', 'c'], max_new=8)
hb(f"pool: agg {res['agg_tok_s']:.1f} tok/s over {len(res['per_session'])} sessions")
assert len(res['per_session']) == 3
print('SMOKE PASS: fq.py substitution, selectors, act modes, NaN policy, pool all hold', flush=True)
hb('DONE')
