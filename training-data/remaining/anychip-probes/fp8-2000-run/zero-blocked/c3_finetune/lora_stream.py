#!/usr/bin/env python3
"""C3 — fine-tune vehicle for the real checkpoint (zero-blocked build,
frees #1573, #1591, #1592).

The block: fine-tuning Glimmer itself — no vehicle fits a 59.6 GB
checkpoint on a 16 GB card as-is. Two vehicles, one file:

  1. In-memory LoRA (`add_lora` + `train_steps`) for checkpoints that fit:
     hand-rolled LoRA (no peft dependency), frozen base, adapters only
     train. Used directly by the C4 vehicles and any small real checkpoint.

  2. `OffloadTrainer` for checkpoints that do NOT fit: weights live on CPU
     (pinned), one transformer block at a time is resident on the GPU for
     its forward and again for its backward (manual gradient checkpointing
     at block granularity + block streaming). LoRA adapters are tiny and
     stay GPU-resident. This is the streamed-weights vehicle the C3 items
     named: peak GPU memory ~= one block + activations of one block +
     adapters, independent of model size. It plugs into any model shaped
     as embed -> ModuleList[blocks] -> norm -> head through a small spec
     (the Glimmer HF layout included: model.embed_tokens / model.layers /
     model.norm / lm_head).

Honest scope: this is a training *vehicle* — it makes the three legs
runnable and measurable (format-following / refusal-behaviour deltas under
FP8 fine-tuning). It is not a throughput competitor to Unsloth; speed is
reported, never claimed. Fixes-first sequencing for real-model LoRA work
is a separate gate (see C2 README) and is not lifted by this file.
"""
import re, time
import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, lin, r=8, alpha=16.0):
        super().__init__()
        self.base = lin
        for p in self.base.parameters():
            p.requires_grad_(False)
        d_in, d_out = lin.in_features, lin.out_features
        dev, dt = lin.weight.device, lin.weight.dtype
        self.A = nn.Parameter(torch.randn(r, d_in, device=dev, dtype=dt) * 0.01)
        self.B = nn.Parameter(torch.zeros(d_out, r, device=dev, dtype=dt))
        self.scaling = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.A.t() @ self.B.t()) * self.scaling


def add_lora(model, r=8, alpha=16.0, name_re=None):
    """Wrap matching nn.Linear modules with LoRALinear. Returns count."""
    targets = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and not isinstance(mod, LoRALinear):
            if name_re is None or re.search(name_re, name):
                targets.append(name)
    for name in targets:
        parent = model
        parts = name.split('.')
        for p in parts[:-1]:
            parent = getattr(parent, p) if not p.isdigit() else parent[int(p)]
        last = parts[-1]
        old = getattr(parent, last) if not last.isdigit() else parent[int(last)]
        new = LoRALinear(old, r, alpha)
        if last.isdigit():
            parent[int(last)] = new
        else:
            setattr(parent, last, new)
    return len(targets)


def lora_params(model):
    return [p for n, p in model.named_parameters()
            if ('.A' in n or '.B' in n) and p.requires_grad]


def train_steps(model, batch, steps=10, lr=1e-3, device='cuda', loss_fn=None):
    """Minimal in-memory LoRA training loop. batch: list of (src, tgt) id
    pairs for an enc-dec-shaped model, or (ids,) for decoder-only (labels =
    ids shifted). Returns the loss trace."""
    model.train()
    opt = torch.optim.AdamW(lora_params(model), lr=lr)
    losses = []
    for step in range(steps):
        src, tgt = batch[step % len(batch)]
        opt.zero_grad()
        if loss_fn is not None:
            loss = loss_fn(model, src, tgt)
        elif tgt is not None:
            logits = model(src, tgt[:, :-1])
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(), tgt[:, 1:].reshape(-1))
        else:
            out = model(src[:, :-1])
            logits = out.logits if hasattr(out, 'logits') else out
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(), src[:, 1:].reshape(-1))
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


class OffloadTrainer:
    """Block-streaming LoRA trainer for checkpoints that do not fit on the
    GPU. Manual block-level gradient checkpointing with streaming:

      forward : blocks move CPU->GPU one at a time under no_grad; only each
                block's INPUT activation is kept (on CPU). GPU peak ~= one
                block + one block's activations.
      backward: blocks are revisited in reverse; each block's forward is
                RECOMPUTED on the GPU with autograd enabled from its stored
                input, differentiated against the incoming gradient, and
                its LoRA grads are copied back to the CPU parameters. No
                autograd graph ever crosses a device move.

    Requirements: blocks must be deterministic in eval mode (no dropout —
    call .eval() on them; LoRA training of LLMs runs dropout-free anyway),
    and the only trainable parameters are LoRA A/B (base frozen), which is
    the C3 use case. Spec: embed_fn(ids)->x on GPU, blocks (callables
    x->x), norm_fn, head_fn on GPU.

    Memory honesty: block inputs for all blocks are kept on CPU — for a
    59.6 GB checkpoint at short fine-tune contexts that is CPU-RAM-sized,
    not GPU-sized. That is the trade this vehicle makes, stated plainly.
    """
    def __init__(self, embed_fn, blocks, norm_fn, head_fn, device='cuda', lr=1e-3):
        self.embed_fn, self.blocks, self.norm_fn, self.head_fn = embed_fn, blocks, norm_fn, head_fn
        self.device = device
        self.params = []
        for b in blocks:
            b.eval()
            self.params += [p for p in b.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=lr)

    def step(self, ids, labels):
        dev = self.device
        # ---- forward (streaming, no grad) ----
        with torch.no_grad():
            x = self.embed_fn(ids.to(dev))
            inputs = [x.detach().to('cpu')]
            for blk in self.blocks:
                blk.to(dev)
                x = blk(x)
                blk.to('cpu')
                inputs.append(x.detach().to('cpu'))
        # ---- head segment (grad enabled, leaf at the final block output) ----
        x_leaf = x.detach().clone().requires_grad_(True)
        h = self.head_fn(self.norm_fn(x_leaf))
        loss = nn.functional.cross_entropy(
            h.reshape(-1, h.shape[-1]).float(), labels.to(dev).reshape(-1))
        loss.backward()
        g = x_leaf.grad.to('cpu')  # dL/d(final block output)
        loss_val = loss.item()
        # ---- backward (reverse, recompute per block) ----
        for i in reversed(range(len(self.blocks))):
            blk = self.blocks[i]
            blk.to(dev)
            xin = inputs[i].to(dev).detach().clone().requires_grad_(True)
            out = blk(xin)
            trainable = [p for p in blk.parameters() if p.requires_grad]
            grads = torch.autograd.grad(out, [xin] + trainable,
                                        grad_outputs=g.to(dev))
            grads_cpu = [gp.detach().to('cpu') for gp in grads[1:]]
            g = grads[0].detach().to('cpu')
            blk.to('cpu')  # params land on CPU BEFORE grads are assigned —
            # assigning a CPU grad to a still-CUDA parameter raises
            for p, gp in zip(trainable, grads_cpu):
                p.grad = gp if p.grad is None else p.grad + gp
        self.opt.step()
        self.opt.zero_grad()
        return loss_val
