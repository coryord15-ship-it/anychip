#!/usr/bin/env python3
"""Battery session 3 - C4 vehicle legs (#1107, #1117, #1133, #1134,
#1160, #1298, #1341) and the C5 leg (#1604). Random-init measuring
vehicles (zero-blocked builds C4/C5) - architecture-shape answers
only, never trained-model claims. FP8 arms via the C2 fake-quant
substitution (per-row E4M3FN weights) on BF16 vehicles."""
import json, os, sys, time
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(_VENV):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
import numpy as np
import torch

ZB = os.path.expanduser("~/fp8-2000-run-zb")
for d in ('c4_vehicles', 'c2_fakequant', 'c5_mixedbatch'):
    sys.path.insert(0, os.path.join(ZB, d))
OUT = os.path.expanduser("~/battery-out")
res = {"boundary": {"device": "RX 9070 XT gfx1201 (torch lane) + "
                    "9900X3D CPU for the split leg",
                    "stack": "torch 2.11.0+rocm7.2",
                    "vehicles": "random-init, fixed seeds (C4 build "
                                "standing: architecture-shape only)",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z")}}
def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

torch.manual_seed(42)
DEV = 'cuda'
import vehicles, fq

def rel_l2(a, b):
    return float(torch.sqrt(torch.sum((a - b) ** 2) / torch.sum(b ** 2)))

def fresh(model_cls, **kw):
    torch.manual_seed(1234)
    m = model_cls(**kw).to(DEV).to(torch.bfloat16).eval()
    return m

def sub(model, name_re=None, skip_re=None):
    rep = fq.substitute(model, fmt='e4m3fn', granularity='per-row',
                        name_re=name_re, skip_re=skip_re)
    return [n for n, _ in rep]

g = torch.Generator().manual_seed(99)
SRC = torch.randint(0, 512, (2, 24), generator=g).to(DEV)
TGT = torch.randint(0, 512, (2, 16), generator=g).to(DEV)
PATCH = torch.randn(2, 20, 96, generator=g).to(DEV).to(torch.bfloat16)

# ---------------- #1134 + #1133: TinyEncDec splits ----------------
beat("enc-dec legs (#1134, #1133)")
try:
    with torch.no_grad():
        ref = fresh(vehicles.TinyEncDec)
        logits_ref = ref(SRC, TGT)
        enc_ref = ref.encode(SRC)
        arms = {}
        # #1134: cross-attn only vs self-attn only vs all
        m = fresh(vehicles.TinyEncDec)
        hit = sub(m, name_re=r'dec\.\d+\.c(q|kv|o)$')
        arms['cross_only'] = {'modules': hit, 'dmg': rel_l2(m(SRC, TGT), logits_ref)}
        m = fresh(vehicles.TinyEncDec)
        hit = sub(m, name_re=r'(enc|dec)\.\d+\.(qkv|o)$')
        arms['self_only'] = {'modules': hit, 'dmg': rel_l2(m(SRC, TGT), logits_ref)}
        m = fresh(vehicles.TinyEncDec)
        hit = sub(m, skip_re=r'^(emb|head)')
        arms['all_fp8'] = {'modules': len(hit), 'dmg': rel_l2(m(SRC, TGT), logits_ref)}
        res['i1134'] = arms
        # #1133: encoder-side vs decoder-side FP8; faithfulness proxies
        def proxies(model):
            lg = model(SRC, TGT)
            enc = model.encode(SRC)
            # source overlap: mean over tgt positions of max cosine
            # similarity between decoder-side states is internal; use
            # logits-space proxies + encoder-state damage
            ent = float(-(torch.softmax(lg.float(), -1) *
                          torch.log_softmax(lg.float(), -1)).sum(-1).mean())
            top1 = float((lg.argmax(-1) == logits_ref.argmax(-1)).float().mean())
            return {'dmg_logits': rel_l2(lg, logits_ref),
                    'enc_state_dmg': rel_l2(enc, enc_ref),
                    'entropy': ent, 'top1_agree': top1}
        m = fresh(vehicles.TinyEncDec); sub(m, name_re=r'^enc\.')
        p_enc = proxies(m)
        m = fresh(vehicles.TinyEncDec); sub(m, name_re=r'^dec\.')
        p_dec = proxies(m)
        ent_ref = float(-(torch.softmax(logits_ref.float(), -1) *
                          torch.log_softmax(logits_ref.float(), -1)).sum(-1).mean())
        res['i1133'] = {'fp8_encoder': p_enc, 'fp8_decoder': p_dec,
                        'ref_entropy': ent_ref,
                        'proxy_note': 'vehicle proxies: output damage, '
                        'encoder-state damage, output entropy shift, '
                        'top-1 agreement - not trained-model scores'}
        beat(f"#1134 {arms}; #1133 enc {p_enc['dmg_logits']:.4f} dec {p_dec['dmg_logits']:.4f}")
except Exception as ex:
    res['i1134_1133_error'] = str(ex)[:300]
    beat(f"enc-dec legs ERROR {str(ex)[:200]}")

# ---------------- #1298: cross (written once) vs self (feedback) ----------------
beat("#1298 KV feedback leg")
try:
    with torch.no_grad():
        aq = fq.ActQuantizer('e4m3fn', 'rne', 'per-token')
        def run_loop(quant_enc=False, quant_feedback=False, steps=16):
            m = fresh(vehicles.TinyEncDec)
            e = m.encode(SRC)
            if quant_enc:
                e = aq(e.float()).to(torch.bfloat16)
            x = TGT[:, :1]
            dmg_curve = []
            refm = fresh(vehicles.TinyEncDec)
            eref = refm.encode(SRC)
            xref = TGT[:, :1]
            for t in range(steps):
                for b in m.dec: x = b(x, e)
                lg = m.head(x)
                for b in refm.dec: xref = b(xref, eref)
                lg_ref = refm.head(xref)
                dmg_curve.append(rel_l2(lg, lg_ref))
                nxt = lg.argmax(-1)[:, -1:]
                emb = m.emb(nxt)
                if quant_feedback:
                    emb = aq(emb.float()).to(torch.bfloat16)
                x = torch.cat([x, emb], dim=1) if t == 0 else \
                    torch.cat([x[:, :1], emb], dim=1) if False else emb if t == 0 else torch.cat([x, emb], 1)
                xref = torch.cat([xref, refm.emb(lg_ref.argmax(-1)[:, -1:])], dim=1)
            return dmg_curve
        c_cross = run_loop(quant_enc=True)
        c_self = run_loop(quant_feedback=True)
        c_none = run_loop()
        res['i1298'] = {'cross_once_curve': [round(v, 4) for v in c_cross],
                        'self_feedback_curve': [round(v, 4) for v in c_self],
                        'control_curve': [round(v, 4) for v in c_none],
                        'note': 'vehicle has no KV-cache object; the '
                        'feedback channel is the generated prefix '
                        'embeddings, the cross channel is the encoder '
                        'output quantized once'}
        beat(f"#1298 cross final {c_cross[-1]:.4f} self final {c_self[-1]:.4f}")
except Exception as ex:
    res['i1298_error'] = str(ex)[:300]
    beat(f"#1298 ERROR {str(ex)[:200]}")

# ---------------- #1117 + #1160: TinyMulti seam ----------------
beat("multimodal legs (#1117, #1160)")
try:
    with torch.no_grad():
        ref = fresh(vehicles.TinyMulti)
        lg_ref = ref(PATCH, TGT)
        v = PATCH
        for b in ref.vis: v = b(v)
        mem_ref = ref.proj(v)
        def arm(names_re, skip=None):
            m = fresh(vehicles.TinyMulti)
            hit = sub(m, name_re=names_re, skip_re=skip)
            vv = PATCH
            for b in m.vis: vv = b(vv)
            mem = m.proj(vv)
            lg = m(PATCH, TGT)
            return {'modules': hit if isinstance(hit, int) else len(hit),
                    'logit_dmg': rel_l2(lg, lg_ref),
                    'seam_dmg': rel_l2(mem, mem_ref)}
        res['i1117'] = {'fp8_vision': arm(r'^vis\.'),
                        'fp8_language': arm(r'^dec\.'),
                        'fp8_projector': arm(r'^proj$')}
        beat(f"#1117 {res['i1117']}")
        # #1160: per-position damage profile, image-side vs text-side
        def pos_profile(names_re):
            m = fresh(vehicles.TinyMulti)
            sub(m, name_re=names_re)
            # final hidden states: rerun decoder stack manually
            vv = PATCH
            for b in m.vis: vv = b(vv)
            mem = m.proj(vv)
            x = m.emb(TGT)
            for b in m.dec: x = b(x, mem)
            vv2 = PATCH
            for b in ref.vis: vv2 = b(vv2)
            mem2 = ref.proj(vv2)
            x2 = ref.emb(TGT)
            for b in ref.dec: x2 = b(x2, mem2)
            per = [float(torch.sqrt(torch.sum((x[:, t] - x2[:, t]) ** 2) /
                                    torch.sum(x2[:, t] ** 2))) for t in range(x.shape[1])]
            return per
        res['i1160'] = {'image_side_profile': [round(v, 4) for v in pos_profile(r'^(vis|proj)')],
                        'text_side_profile': [round(v, 4) for v in pos_profile(r'^dec\.')]}
        beat(f"#1160 profiles recorded")
except Exception as ex:
    res['i1117_1160_error'] = str(ex)[:300]
    beat(f"multimodal legs ERROR {str(ex)[:200]}")

# ---------------- #1341: TinyMLA latent vs expanded ----------------
beat("#1341 MLA latent leg")
try:
    with torch.no_grad():
        ids = torch.randint(0, 512, (2, 32), generator=g).to(DEV)
        ref = fresh(vehicles.TinyMLA)
        lg_ref, _ = ref(ids)
        aq = fq.ActQuantizer('e4m3fn', 'rne', 'per-token')
        m = fresh(vehicles.TinyMLA)
        lg_lat, caches = m(ids, latent_quant=lambda t: aq(t.float()).to(torch.bfloat16))
        dmg_lat = rel_l2(lg_lat, lg_ref)
        # expanded arm: fake-quantize up_k/up_v OUTPUTS via hooks
        m2 = fresh(vehicles.TinyMLA)
        handles = []
        def hook(mod, inp, out):
            return aq(out.float()).to(torch.bfloat16)
        for blk in m2.blocks:
            handles.append(blk.up_k.register_forward_hook(hook))
            handles.append(blk.up_v.register_forward_hook(hook))
        lg_exp, _ = m2(ids)
        for h in handles: h.remove()
        dmg_exp = rel_l2(lg_exp, lg_ref)
        res['i1341'] = {
            'latent': {'dmg': dmg_lat, 'cache_bytes_per_token': 32,
                       'dmg_per_byte': dmg_lat / 32},
            'expanded': {'dmg': dmg_exp, 'cache_bytes_per_token': 2 * 128,
                         'dmg_per_byte': dmg_exp / 256},
            'note': 'FP8 storage both arms (1 B/value); latent lc=32, '
                    'expanded K+V = 2*128 values/token'}
        beat(f"#1341 latent {dmg_lat:.4f} ({dmg_lat/32:.5f}/B) expanded {dmg_exp:.4f} ({dmg_exp/256:.5f}/B)")
except Exception as ex:
    res['i1341_error'] = str(ex)[:300]
    beat(f"#1341 ERROR {str(ex)[:200]}")

# ---------------- #1107: SplitBlock ----------------
beat("#1107 split leg")
try:
    import vehicles as V
    def bench(attn_dev, ffn_dev, fp8_attn, reps=50):
        torch.manual_seed(777)
        blk = V.SplitBlock(128, 4, 256, attn_dev, ffn_dev)
        blk = blk.to(torch.bfloat16)
        if fp8_attn:
            fq.substitute(blk, fmt='e4m3fn', granularity='per-row',
                          name_re=r'^(qkv|o)$')
        x = torch.randn(4, 64, 128, generator=g)
        with torch.no_grad():
            for _ in range(5):
                y, tm = blk(x.to(attn_dev) if attn_dev == 'cuda' else x)
            ts = []
            tms = []
            for _ in range(reps):
                t0 = time.perf_counter()
                y, tm = blk(x.to(attn_dev) if attn_dev == 'cuda' else x)
                if attn_dev == 'cuda': torch.cuda.synchronize()
                ts.append(time.perf_counter() - t0)
                tms.append(tm)
        med = float(np.median(ts)) * 1000
        agg = {k: float(np.median([t[k] for t in tms])) * 1000 for k in tms[0]}
        return {'e2e_ms_median': med, 'breakdown_ms': agg}
    res['i1107'] = {
        'split_bf16': bench('cuda', 'cpu', False),
        'split_fp8_attn': bench('cuda', 'cpu', True),
        'all_gpu_bf16': bench('cuda', 'cuda', False),
        'all_cpu_bf16': bench('cpu', 'cpu', False),
    }
    beat(f"#1107 {json.dumps(res['i1107'], default=str)[:300]}")
except Exception as ex:
    res['i1107_error'] = str(ex)[:300]
    beat(f"#1107 ERROR {str(ex)[:200]}")

# ---------------- #1604: C5 mixed batch ----------------
beat("#1604 mixed-batch leg")
try:
    import mixed_engine as me
    model = me.make_model(seed=7)
    mb = me.to_dev(model, DEV)
    mf = me.pack_model(mb)
    eng = me.MixedEngine(mb, mf, DEV)
    arms = {}
    arms['bf16_x8'] = eng.run_batch([('bf16', None)] * 8, steps=16)
    arms['mixed_4bf16_4fp8'] = eng.run_batch([('bf16', None)] * 4 + [('fp8', None)] * 4, steps=16)
    arms['fp8_x8'] = eng.run_batch([('fp8', None)] * 8, steps=16)
    arms['mixed_8bf16_8fp8'] = eng.run_batch([('bf16', None)] * 8 + [('fp8', None)] * 8, steps=16)
    arms['bf16_x16'] = eng.run_batch([('bf16', None)] * 16, steps=16)
    res['i1604'] = arms
    beat(f"#1604 {arms}")
except Exception as ex:
    res['i1604_error'] = str(ex)[:300]
    beat(f"#1604 ERROR {str(ex)[:200]}")

with open(os.path.join(OUT, 's3_c4c5.json'), 'w') as f:
    json.dump(res, f, indent=1, default=str)
beat("s3 c4c5 complete")
