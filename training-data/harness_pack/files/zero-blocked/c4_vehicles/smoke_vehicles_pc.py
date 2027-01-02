#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""PC smoke for C4 vehicles + C5 mixed batch + C3 LoRA mechanics.
Pure torch. Short (<120 s). Prints SMOKE PASS/FAIL per build."""
import time
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:6.1f}s] {m}', flush=True)
ZB = os.path.expanduser('~/fp8-2000-run-zb')
sys.path.insert(0, f'{ZB}/c4_vehicles'); sys.path.insert(0, f'{ZB}/c2_fakequant')
sys.path.insert(0, f'{ZB}/c3_finetune'); sys.path.insert(0, f'{ZB}/c5_mixedbatch')
import torch
from vehicles import TinyEncDec, TinyMulti, TinyMLA, SplitBlock
from fq import substitute, ActQuantizer
torch.manual_seed(1)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
hb(f'device {DEV}')

# enc-dec: forward + FP8-on-encoder-only substitution (the #1133 split)
ed = TinyEncDec().to(DEV)
src = torch.randint(0, 512, (2, 12), device=DEV); tgt = torch.randint(0, 512, (2, 9), device=DEV)
with torch.no_grad(): base = ed(src, tgt)
rep = substitute(ed, name_re=r'^enc\.')
assert rep and all(n.startswith('enc.') for n, _ in rep)
with torch.no_grad(): sub = ed(src, tgt)
rel = ((sub - base).float().pow(2).mean().sqrt() / base.float().pow(2).mean().sqrt()).item()
hb(f'enc-dec ok; enc-only FP8 relRMS {rel:.4f} over {len(rep)} modules')
assert rel < 0.15

# multimodal seam
mm = TinyMulti().to(DEV)
patches = torch.randn(2, 10, 96, device=DEV)
with torch.no_grad(): out = mm(patches, tgt)
assert out.shape == (2, 9, 512)
rep = substitute(mm, name_re=r'^vis\.')
hb(f'multimodal ok; vis-only FP8 over {len(rep)} modules')

# MLA: latent cache grows, decode step works, latent-quant arm runs
mla = TinyMLA().to(DEV)
ids = torch.randint(0, 512, (2, 16), device=DEV)
with torch.no_grad():
    logits, caches = mla(ids)
    assert caches[0].shape == (2, 16, 32), caches[0].shape
    aq = ActQuantizer('e4m3fn', 'rne', 'per-tensor')
    logits2, caches2 = mla(ids[:, :1], caches=None, latent_quant=aq)
    step, caches3 = mla(ids[:, :1], caches=caches)
    assert caches3[0].shape == (2, 17, 32)
hb('MLA ok: latent cache (2,16,32), quant arm + decode step run')

# split block (attn GPU / FFN CPU when a GPU exists; else both CPU)
sb = SplitBlock(attn_dev=DEV, ffn_dev='cpu')
y, tm = sb(torch.randn(2, 8, 128))
assert y.shape == (2, 8, 128)
hb(f'split block ok: timings { {k: round(v, 4) for k, v in tm.items()} }')

# C5 mixed-precision batch
from mixed_engine import MixedEngine, make_model, to_dev, pack_model
M = to_dev(make_model(), DEV); PM = pack_model(M)
eng = MixedEngine(M, PM, DEV)
res = eng.run_batch([('bf16', 24), ('fp8', 24), ('bf16', 24), ('fp8', 24)], steps=8)
solo = eng.run_batch([('bf16', 24)], steps=8)
hb(f"C5: mixed batch wall {res['wall_s']:.3f}s; bf16 slot latency mixed {res['bf16_latency_ms']:.2f} ms vs solo {solo['bf16_latency_ms']:.2f} ms")
assert res['bf16_latency_ms'] > 0 and solo['bf16_latency_ms'] > 0

# C3 LoRA mechanics on a small in-memory model
from lora_stream import add_lora, train_steps, OffloadTrainer
from vehicles import EncBlock
toy = TinyEncDec(nl=1).to(DEV)
n_lora = add_lora(toy, r=4, name_re=r'enc\.0\.qkv|dec\.0\.qkv')
assert n_lora == 2, n_lora
losses = train_steps(toy, [(src, tgt)], steps=3, device=DEV)
hb(f'C3: LoRA on {n_lora} modules, losses {[round(l, 3) for l in losses]}')
assert all(l == l and l > 0 for l in losses)

# C3 OffloadTrainer: blocks on CPU, one at a time on the device
emb = torch.nn.Embedding(512, 128)
blocks = [EncBlock(128, 4, 256) for _ in range(2)]
for b in blocks: add_lora(b, r=4, name_re=r'qkv')
norm = torch.nn.LayerNorm(128); head = torch.nn.Linear(128, 512)
trainer = OffloadTrainer(lambda i: emb.to(DEV)(i), blocks,
                         lambda x: norm.to(DEV)(x), lambda x: head.to(DEV)(x), device=DEV)
ids = torch.randint(0, 512, (1, 8))
l1 = trainer.step(ids, ids); l2 = trainer.step(ids, ids)
hb(f'C3 offload: step losses {l1:.3f} -> {l2:.3f} (blocks streamed, LoRA stepped)')
assert l1 == l1 and l2 == l2 and l1 > 0 and l2 > 0
print('SMOKE PASS: C4 vehicles, C5 mixed batch, C3 LoRA mechanics all hold', flush=True)
hb('DONE')
