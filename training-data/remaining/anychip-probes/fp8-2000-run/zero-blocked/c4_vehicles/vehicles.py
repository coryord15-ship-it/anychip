#!/usr/bin/env python3
"""C4 — small vehicle models for absent architectures (zero-blocked build).

The blocks were "no enc-dec / multimodal / MLA checkpoint on the box." The
buildable answer is vehicles: small, correct implementations of each
missing architecture class, built from nn.Linear throughout so the C2
fake-quant substitution (per-layer / per-module selectors) applies to them
unchanged. The campaign questions are about FP8 behaviour *in these
architectures* (cross-attention seams, modality seams, latent-KV), and a
vehicle answers them at vehicle scale; a pretrained checkpoint of the same
class can be swapped in later without changing the harness — the vehicle
is the missing piece, the weights are data.

Vehicles:
  TinyEncDec   — encoder-decoder transformer with cross-attention (#1133,
                 #1134, #1298)
  TinyMulti    — vision-encoder -> projector seam -> decoder (#1117, #1160)
  TinyMLA      — multi-head latent attention: KV cached as a compressed
                 latent, expanded per head at use (#1341)
  SplitBlock   — sub-layer split forward: attention on GPU, FFN on CPU,
                 with transfer timing (#1107)
All weights random-init, fixed seeds. These are measuring vehicles, in the
same standing as the session-9 miniature engine — not trained models.
"""
import math, time
import torch
import torch.nn as nn


def _attn(q, k, v, mask=None):
    d = q.shape[-1]
    s = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(d)
    if mask is not None:
        s = s + mask
    return torch.matmul(torch.softmax(s, -1), v)


def _causal(t, dev):
    return torch.triu(torch.full((t, t), float('-inf'), device=dev), 1)


class EncBlock(nn.Module):
    def __init__(self, d, nh, ff):
        super().__init__()
        self.nh, self.dh = nh, d // nh
        self.qkv = nn.Linear(d, 3 * d); self.o = nn.Linear(d, d)
        self.f1 = nn.Linear(d, ff); self.f2 = nn.Linear(ff, d)
        self.n1 = nn.LayerNorm(d); self.n2 = nn.LayerNorm(d)

    def forward(self, x):
        b, t, d = x.shape
        qkv = self.qkv(self.n1(x)).view(b, t, 3, self.nh, self.dh)
        q, k, v = [qkv[:, :, i].transpose(1, 2) for i in range(3)]
        x = x + self.o(_attn(q, k, v).transpose(1, 2).reshape(b, t, d))
        x = x + self.f2(torch.relu(self.f1(self.n2(x))))
        return x


class DecBlock(nn.Module):
    def __init__(self, d, nh, ff):
        super().__init__()
        self.nh, self.dh = nh, d // nh
        self.qkv = nn.Linear(d, 3 * d); self.o = nn.Linear(d, d)
        self.cq = nn.Linear(d, d); self.ckv = nn.Linear(d, 2 * d); self.co = nn.Linear(d, d)
        self.f1 = nn.Linear(d, ff); self.f2 = nn.Linear(ff, d)
        self.n1 = nn.LayerNorm(d); self.n2 = nn.LayerNorm(d); self.n3 = nn.LayerNorm(d)

    def forward(self, x, enc):
        b, t, d = x.shape
        s = enc.shape[1]
        h = self.n1(x)
        qkv = self.qkv(h).view(b, t, 3, self.nh, self.dh)
        q, k, v = [qkv[:, :, i].transpose(1, 2) for i in range(3)]
        x = x + self.o(_attn(q, k, v, _causal(t, x.device)).transpose(1, 2).reshape(b, t, d))
        h = self.n2(x)
        cq = self.cq(h).view(b, t, self.nh, self.dh).transpose(1, 2)
        ckv = self.ckv(enc).view(b, s, 2, self.nh, self.dh)
        ck, cv = ckv[:, :, 0].transpose(1, 2), ckv[:, :, 1].transpose(1, 2)
        x = x + self.co(_attn(cq, ck, cv).transpose(1, 2).reshape(b, t, d))
        x = x + self.f2(torch.relu(self.f1(self.n3(x))))
        return x


class TinyEncDec(nn.Module):
    """T5-shape encoder-decoder. FP8/BF16 split legs (#1133) substitute the
    encoder or the decoder only, via C2 selectors on 'enc'/'dec' names;
    cross-attention split (#1134) selects the c* modules."""
    def __init__(self, vocab=512, d=128, nh=4, ff=256, nl=2):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.enc = nn.ModuleList([EncBlock(d, nh, ff) for _ in range(nl)])
        self.dec = nn.ModuleList([DecBlock(d, nh, ff) for _ in range(nl)])
        self.head = nn.Linear(d, vocab)

    def forward(self, src, tgt):
        e = self.emb(src)
        for b in self.enc: e = b(e)
        x = self.emb(tgt)
        for b in self.dec: x = b(x, e)
        return self.head(x)

    def encode(self, src):
        e = self.emb(src)
        for b in self.enc: e = b(e)
        return e


class TinyMulti(nn.Module):
    """Vision tower -> projector seam -> language decoder (#1117: FP8 in the
    encoder vs FP8 in the language layers; #1160: the seam itself).
    'Patches' are pre-embedded vectors — the vehicle grades the seam and the
    towers, not a patch embedder."""
    def __init__(self, vocab=512, d=128, nh=4, ff=256, nl=2, dv=96):
        super().__init__()
        self.vis = nn.ModuleList([EncBlock(dv, 4, ff) for _ in range(nl)])
        self.proj = nn.Linear(dv, d)
        self.dec = nn.ModuleList([DecBlock(d, nh, ff) for _ in range(nl)])
        self.emb = nn.Embedding(vocab, d)
        self.head = nn.Linear(d, vocab)

    def forward(self, patches, tgt):
        v = patches
        for b in self.vis: v = b(v)
        mem = self.proj(v)
        x = self.emb(tgt)
        for b in self.dec: x = b(x, mem)
        return self.head(x)


class TinyMLA(nn.Module):
    """Multi-head latent attention (DeepSeek-shape): keys/values are cached
    as ONE compressed latent per token (dim lc << nh*dh); per-head K/V are
    expanded from the latent at use. #1341 asks what FP8 costs on the small
    latent vs on expanded K/V — the cache object here IS the latent, so the
    two arms are: substitute the down/up projections, or fake-quant the
    cached latent itself with fq_act_hook."""
    def __init__(self, vocab=512, d=128, nh=4, ff=256, nl=2, lc=32):
        super().__init__()
        self.nh, self.dh, self.lc, self.d = nh, d // nh, lc, d
        self.emb = nn.Embedding(vocab, d)
        self.head = nn.Linear(d, vocab)
        self.blocks = nn.ModuleList()
        for _ in range(nl):
            m = nn.Module()
            m.q = nn.Linear(d, d)
            m.down = nn.Linear(d, lc)            # -> latent
            m.up_k = nn.Linear(lc, d); m.up_v = nn.Linear(lc, d)
            m.o = nn.Linear(d, d)
            m.f1 = nn.Linear(d, ff); m.f2 = nn.Linear(ff, d)
            m.n1 = nn.LayerNorm(d); m.n2 = nn.LayerNorm(d)
            self.blocks.append(m)

    def forward(self, ids, caches=None, latent_quant=None):
        """caches: list of latent tensors (b, t, lc) per block, or None.
        latent_quant: optional callable applied to the latent before caching
        (the FP8-on-latent arm). Returns (logits, new_caches)."""
        x = self.emb(ids)
        b, t, d = x.shape
        new_caches = []
        for i, m in enumerate(self.blocks):
            h = m.n1(x)
            q = m.q(h).view(b, t, self.nh, self.dh).transpose(1, 2)
            lat = m.down(h)
            if latent_quant is not None:
                lat = latent_quant(lat)
            if caches is not None and caches[i] is not None:
                lat_full = torch.cat([caches[i], lat], dim=1)
            else:
                lat_full = lat
            new_caches.append(lat_full)
            k = m.up_k(lat_full).view(b, -1, self.nh, self.dh).transpose(1, 2)
            v = m.up_v(lat_full).view(b, -1, self.nh, self.dh).transpose(1, 2)
            s = lat_full.shape[1]
            mask = torch.triu(torch.full((t, s), float('-inf'), device=x.device), s - t + 1) if t > 1 or s > t else None
            a = _attn(q, k, v, mask).transpose(1, 2).reshape(b, t, d)
            x = x + m.o(a)
            x = x + m.f2(torch.relu(m.f1(m.n2(x))))
        return self.head(x), new_caches


class SplitBlock(nn.Module):
    """#1107: attention on one device, FFN on another, transfers explicit.
    forward returns (out, timings) so the leg measures transfer vs compute
    instead of guessing it."""
    def __init__(self, d=128, nh=4, ff=256, attn_dev='cuda', ffn_dev='cpu'):
        super().__init__()
        self.nh, self.dh = nh, d // nh
        self.qkv = nn.Linear(d, 3 * d); self.o = nn.Linear(d, d)
        self.f1 = nn.Linear(d, ff); self.f2 = nn.Linear(ff, d)
        self.n1 = nn.LayerNorm(d); self.n2 = nn.LayerNorm(d)
        self.attn_dev, self.ffn_dev = attn_dev, ffn_dev
        for mod in (self.qkv, self.o, self.n1): mod.to(attn_dev)
        for mod in (self.f1, self.f2, self.n2): mod.to(ffn_dev)

    def forward(self, x):
        tm = {}
        t0 = time.time()
        b, t, d = x.shape
        h = self.n1(x.to(self.attn_dev))
        qkv = self.qkv(h).view(b, t, 3, self.nh, self.dh)
        q, k, v = [qkv[:, :, i].transpose(1, 2) for i in range(3)]
        a = self.o(_attn(q, k, v, _causal(t, h.device)).transpose(1, 2).reshape(b, t, d))
        x = x.to(self.attn_dev) + a
        tm['attn_s'] = time.time() - t0
        t0 = time.time()
        xf = x.to(self.ffn_dev)
        tm['h2d_ffn_s'] = time.time() - t0
        t0 = time.time()
        y = xf + self.f2(torch.relu(self.f1(self.n2(xf))))
        tm['ffn_s'] = time.time() - t0
        return y, tm
