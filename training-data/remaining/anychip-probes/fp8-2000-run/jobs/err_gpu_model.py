#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 7, ERR gpu+model legs: lane cells (743, 767, 784, 785,
788, 789, 806, 832, 833) and model cells (744-746, 807-815, 834-837, 841,
842, 844, 848, 850) with real Glimmer weights where the loader finds them.
Checkpointed per cell to ~/fp8-2000-run-out/err_gpu_model.json."""
import glob, json, struct, time
import numpy as np
import torch
import triton
import triton.language as tl
t0 = time.time()
OUTD = os.path.expanduser('~/fp8-2000-run-out'); os.makedirs(OUTD, exist_ok=True)
OUT = f'{OUTD}/err_gpu_model2.json'
R = {}
if os.path.exists(OUT):
    try: R = json.load(open(OUT))
    except Exception: R = {}
def prog(m):
    print(f'[{time.time()-t0:7.1f}s] {m}', flush=True)
    try: json.dump(R, open(OUT, 'w'), indent=1, default=float)
    except Exception as e: print('ckpt fail', e, flush=True)
def done(n): return str(n) in R
dev = 'cuda'
E4 = torch.float8_e4m3fn; E5 = torch.float8_e5m2
rng = np.random.default_rng(7310)
prog(f'device {torch.cuda.get_device_name(0)}')
TS = lambda: torch.tensor([0.05], device=dev)

def smm(a, b, fmt=E4):
    return torch._scaled_mm(a, b.t(), scale_a=TS(), scale_b=TS(), out_dtype=torch.float32)
def ref_of(a32, b32):  # a32 [M,K] fp32 (pre-cast values), b32 [N,K]
    return (a32.double() @ b32.double().t()).cpu().numpy()
def q_cpu(x, fmt_t, scale):
    return (x / scale).to(fmt_t)

@triton.jit
def _g(A, B, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    grid_n = tl.cdiv(N, BN)
    pid_m = pid // grid_n; pid_n = pid % grid_n
    rm = pid_m * BM + tl.arange(0, BM); rn = pid_n * BN + tl.arange(0, BN); rk = tl.arange(0, BK)
    a_ptrs = A + rm[:, None] * K + rk[None, :]
    b_ptrs = B + rk[:, None] * N + rn[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(a_ptrs); b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BK; b_ptrs += BK * N
    c_ptrs = C + rm[:, None] * N + rn[None, :]
    tl.store(c_ptrs, acc.to(tl.float32))
def triton_mm(a, b):  # a [M,K] fp8, b [K,N] fp8 -> [M,N] fp32
    M, K = a.shape; Kb, N = b.shape
    c = torch.empty((M, N), device=dev, dtype=torch.float32)
    BM, BN, BK = 64, 64, 64
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    _g[grid](a, b, c, M, N, K, BM, BN, BK)
    return c

# ---------------- lane cells ----------------
def mk_ops(M, K, N, seed, fmt=E4, scale=10.0):
    r = np.random.default_rng(seed)
    a32 = torch.tensor(r.standard_normal((M, K)) * scale, dtype=torch.float32, device=dev)
    b32 = torch.tensor(r.standard_normal((N, K)) * scale, dtype=torch.float32, device=dev)
    sa = float(a32.abs().max()) / 400.0; sb = float(b32.abs().max()) / 400.0
    a = (a32 / sa).to(fmt).contiguous(); b = (b32 / sb).to(fmt).contiguous()
    return a32, b32, a, b, sa, sb
def smm2(a, b, sa, sb, fmt=E4):
    return torch._scaled_mm(a, b.t(), scale_a=torch.tensor([sa], device=dev),
                            scale_b=torch.tensor([sb], device=dev), out_dtype=torch.float32)

if not done(743):
    a32, b32, a, b, sa, sb = mk_ops(512, 512, 512, 743)
    o = smm2(a, b, sa, sb).cpu().numpy().astype(np.float64)
    ref = ref_of(a32.cpu(), b32.cpu())
    err = np.abs(o - ref)
    M = N = 512
    ii = np.arange(M)[:, None]; jj = np.arange(N)[None, :]
    for T in (64, 128):
        on_b = ((ii % T == 0) | (jj % T == 0) | (ii % T == T - 1) | (jj % T == T - 1))
        R['743'] = R.get('743', {}); R['743'][f'tile{T}'] = {
            'boundary_mean': float(err[on_b].mean()), 'interior_mean': float(err[~on_b].mean()),
            'ratio': float(err[on_b].mean() / err[~on_b].mean())}
    per = {}; base = err.mean(axis=0)
    for P in (32, 64, 128, 256):
        prof = np.array([base[j::P].mean() for j in range(P)])
        per[f'P{P}'] = {'profile_cv': float(prof.std() / prof.mean()), 'max_over_min': float(prof.max() / prof.min())}
    R['833'] = per
    prog(f"743/833: {R['743']} {per}")

if not done(767):
    res = {}
    for tag, fmt, code in (('nan_e4m3fn', E4, 0x7F), ('inf_e5m2', E5, 0x7C), ('nan_e5m2', E5, 0x7E)):
        a32, b32, a, b, sa, sb = mk_ops(128, 128, 128, 767, fmt)
        a.view(torch.uint8)[0, 0] = code
        o = smm2(a, b, sa, sb, fmt).cpu().numpy()
        res[tag] = {'nonfinite_outputs': int((~np.isfinite(o)).sum()), 'total': int(o.size),
                    'row0_nonfinite': int((~np.isfinite(o[0])).sum()), 'other_rows_nonfinite': int((~np.isfinite(o[1:])).sum())}
    R['767'] = res; prog(f'767: {res}')

if not done(784):
    a32, b32, a, b, sa, sb = mk_ops(256, 256, 256, 784)
    o0 = smm2(a, b, sa, sb)
    diff_t = sum(int((smm2(a, b, sa, sb) != o0).sum()) for _ in range(19))
    b_kn = b.t().contiguous()
    t0o = triton_mm(a, b_kn)
    diff_tr = sum(int((triton_mm(a, b_kn) != t0o).sum()) for _ in range(9))
    R['784'] = {'torch_diff_elements_19_runs': diff_t, 'triton_diff_elements_9_runs': diff_tr, 'total': 256 * 256}
    prog(f"784: {R['784']}")

if not done(785):
    a32, b32, a, b, sa, sb = mk_ops(256, 256, 256, 785)
    ref = ref_of(a32.cpu(), b32.cpu())
    et = smm2(a, b, sa, sb).cpu().numpy().astype(np.float64) - ref
    b_kn = b.t().contiguous()
    er = triton_mm(a, b_kn).cpu().numpy().astype(np.float64) * (sa * sb) - ref
    R['785'] = {'corr_torch_triton_errors': float(np.corrcoef(et.ravel(), er.ravel())[0, 1]),
                'torch_bias': float(et.mean()), 'triton_bias': float(er.mean()),
                'torch_meanabs': float(np.abs(et).mean()), 'triton_meanabs': float(np.abs(er).mean())}
    prog(f"785: {R['785']}")

if not done(788):
    a32, b32, a, b0, sa, sb = mk_ops(256, 256, 256, 788)
    ref = ref_of(a32.cpu(), b32.cpu())
    def cast_sr(x, s):
        xs = x / s; ax = xs.abs()
        e = torch.floor(torch.log2(ax.clamp(min=1e-30)))
        step = torch.pow(2.0, e - 3)
        return (xs + (torch.rand_like(xs) - 0.5) * step).to(E4)
    errs = {}
    for tag, fn in (('rne', lambda x, s: (x / s).to(E4)), ('sr', cast_sr)):
        a = fn(a32, sa).contiguous(); b = fn(b32, sb).contiguous()
        e = smm2(a, b, sa, sb).cpu().numpy().astype(np.float64) - ref
        errs[tag] = {'bias': float(e.mean()), 'mean_abs': float(np.abs(e).mean()), 'p99': float(np.percentile(np.abs(e), 99))}
    R['788'] = errs; prog(f'788: {errs}')

if not done(789):
    res = {}
    try:
        a32 = torch.tensor(rng.standard_normal((64, 128)) * 3, dtype=torch.float32, device=dev, requires_grad=True)
        b32 = torch.tensor(rng.standard_normal((128, 128)) * 3, dtype=torch.float32, device=dev, requires_grad=True)
        sa = float(a32.abs().max()) / 400.0; sb = float(b32.abs().max()) / 400.0
        a = (a32 / sa).to(E4); b = (b32 / sb).to(E4)
        o = torch._scaled_mm(a, b.t(), scale_a=torch.tensor([sa], device=dev),
                             scale_b=torch.tensor([sb], device=dev), out_dtype=torch.float32)
        o.sum().backward()
        res['backward_runs'] = True
        gref_a = torch.ones((64, 128), device=dev) @ b32.detach()
        res['grad_a_rel_err'] = float((a32.grad - gref_a).norm() / gref_a.norm())
    except Exception as ex:
        res['backward_runs'] = False; res['error'] = str(ex)[:200]
    R['789'] = res; prog(f'789: {res}')
    # hand-rolled backward GEMMs (the STE pattern): grad_x = g @ W, grad_W = g^T @ x, both as forward _scaled_mm calls
    try:
        g = torch.tensor(rng.standard_normal((64, 128)) * 3, dtype=torch.float32, device=dev)
        Wm = torch.tensor(rng.standard_normal((128, 128)) * 3, dtype=torch.float32, device=dev)
        xm = torch.tensor(rng.standard_normal((64, 128)) * 3, dtype=torch.float32, device=dev)
        def q2(x):
            s_ = float(x.abs().max()) / 400.0
            return (x / s_).to(E4), s_
        gq, sg = q2(g); Wq, sW = q2(Wm); xq, sx_ = q2(xm)
        gx = torch._scaled_mm(gq, Wq.t(), scale_a=torch.tensor([sg], device=dev), scale_b=torch.tensor([sW], device=dev), out_dtype=torch.float32)
        gw = torch._scaled_mm(gq.t(), xq.t(), scale_a=torch.tensor([sg], device=dev), scale_b=torch.tensor([sx_], device=dev), out_dtype=torch.float32)
        fwd = torch._scaled_mm(xq, Wq.t(), scale_a=torch.tensor([sx_], device=dev), scale_b=torch.tensor([sW], device=dev), out_dtype=torch.float32)
        ef = (fwd - xm @ Wm).cpu().numpy(); egx = (gx - g @ Wm).cpu().numpy(); egw = (gw - g.t() @ xm).cpu().numpy()
        R['789']['handrolled'] = {'fwd_bias': float(ef.mean()), 'gradx_bias': float(egx.mean()), 'gradw_bias': float(egw.mean()),
                                  'fwd_meanabs': float(np.abs(ef).mean()), 'gradx_meanabs': float(np.abs(egx).mean()),
                                  'gradw_meanabs': float(np.abs(egw).mean())}
    except Exception as ex:
        R['789']['handrolled_error'] = str(ex)[:160]
    prog(f"789 handrolled: {R['789'].get('handrolled', R['789'].get('handrolled_error'))}")

if not done(806):
    a32, b32, a, b, sa, sb = mk_ops(64, 64, 64, 806)
    o_pos = smm2(a, b, sa, sb)
    av = a.view(torch.uint8).clone()
    av = torch.where(av == 0, torch.tensor(0x80, dtype=torch.uint8, device=dev), av)
    o_neg = smm2(av.view(E4), b, sa, sb)
    R['806'] = {'outputs_differ': int((o_pos != o_neg).sum()), 'total': 64 * 64,
                'note': 'all zero codes in A flipped +0 -> -0'}
    prog(f"806: {R['806']}")

if not done(832):
    K = N = 256
    r832 = np.random.default_rng(832)
    row = torch.tensor(r832.standard_normal((1, K)) * 3, dtype=torch.float32, device=dev)
    b32 = torch.tensor(r832.standard_normal((N, K)) * 3, dtype=torch.float32, device=dev)
    batch = torch.cat([row, torch.tensor(r832.standard_normal((255, K)) * 3, dtype=torch.float32, device=dev)], 0)
    sa = float(batch.abs().max()) / 400.0; sb = float(b32.abs().max()) / 400.0
    ref = ref_of(row.cpu(), b32.cpu())
    bb = (b32 / sb).to(E4).contiguous()
    e_alone = smm2((row / sa).to(E4).contiguous(), bb, sa, sb).cpu().numpy().astype(np.float64) - ref
    e_batch = smm2((batch / sa).to(E4).contiguous(), bb, sa, sb).cpu().numpy().astype(np.float64)[0] - ref
    R['832'] = {'gpu_err_alone_meanabs': float(np.abs(e_alone).mean()), 'gpu_err_in_batch_meanabs': float(np.abs(e_batch).mean()),
                'gpu_bitwise_same': bool(np.array_equal(e_alone, e_batch))}
    prog(f"832: {R['832']}")

# ---------------- model cells ----------------
GLIMMER_DIR = '/mnt/nvme-stage/models/glimmer-1.5-hf'
def read_one(path, want):
    """Direct-seek read of ONE tensor (the shard-walking generator OOM-kills
    the job sandbox on big shards - diagnosed 2027-01-01)."""
    with open(path, 'rb') as f:
        hlen = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(hlen)); base = 8 + hlen
        meta = header[want]
        b0, b1 = meta['data_offsets']; f.seek(base + b0); raw = f.read(b1 - b0)
        dt = meta['dtype']
        if dt == 'BF16':
            u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32); arr = (u << 16).view(np.float32)
        elif dt == 'F16': arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        elif dt == 'F32': arr = np.frombuffer(raw, dtype=np.float32)
        else: raise ValueError(dt)
        return np.ascontiguousarray(arr, dtype=np.float32), tuple(meta['shape'])
def load_t(want_sub, want_layer=None):
    for sp in sorted(glob.glob(os.path.join(GLIMMER_DIR, '*.safetensors'))):
        with open(sp, 'rb') as f:
            hlen = struct.unpack('<Q', f.read(8))[0]; header = json.loads(f.read(hlen))
        for name in header:
            if want_sub in name and (want_layer is None or f'layers.{want_layer}.' in name):
                arr, shape = read_one(sp, name)
                return name, arr.reshape(shape), shape
    raise KeyError(want_sub)
def to_dev(x): return torch.tensor(x, dtype=torch.float32, device=dev)
def qmm(x, W, fmt=E4, smode='tensor'):  # x [T,K], W [N,K] -> x@W.T with both quantised
    if smode == 'tensor':
        sx = x.abs().max() / 448.0 if fmt == E4 else x.abs().max() / 57344.0
        sw = W.abs().max() / 448.0 if fmt == E4 else W.abs().max() / 57344.0
    else:
        sx = (x.abs().max(dim=1, keepdim=True).values / 448.0).clamp(min=1e-12)
        sw = (W.abs().max(dim=1, keepdim=True).values / 448.0).clamp(min=1e-12)
    xq = (x / sx).to(fmt); Wq = (W / sw).to(fmt) if smode == 'tensor' else (W / sw).to(fmt)
    if smode == 'tensor':
        return torch._scaled_mm(xq.contiguous(), Wq.t(), scale_a=torch.tensor([float(sx)], device=dev),
                                scale_b=torch.tensor([float(sw)], device=dev), out_dtype=torch.float32)
    # per-row scales unsupported by _scaled_mm row mode for activations here; emulate with dequant matmul
    xd = xq.float() * sx; Wd = Wq.float() * (sw if smode == 'tensor' else sw)
    return xd @ Wd.t()

found = {}
if not done('weights'):
    for tag, sub, layer in (('q', 'q_proj', 10), ('k', 'k_proj', 10), ('v', 'v_proj', 10), ('o', 'o_proj', 10),
                            ('gate', 'gate_proj', 10), ('up', 'up_proj', 10), ('down', 'down_proj', 10),
                            ):
        try:
            name, arr, shape = load_t(sub, layer); found[tag] = (name, shape)
        except Exception as ex:
            found[tag] = ('MISSING', str(ex)[:60])
    R['weights'] = {k: [v[0], list(v[1]) if isinstance(v[1], tuple) else v[1]] for k, v in found.items()}
    prog(f"weights: {R['weights']}")

W = {}
for tag, sub, layer in (('q', 'q_proj', 10), ('k', 'k_proj', 10), ('v', 'v_proj', 10), ('o', 'o_proj', 10),
                        ('gate', 'gate_proj', 10), ('up', 'up_proj', 10), ('down', 'down_proj', 10)):
    try: W[tag] = to_dev(load_t(sub, layer)[1])
    except Exception: W[tag] = None
H = W['q'].shape[1] if W.get('q') is not None else 2048
T = 128
x_act = torch.tensor(rng.standard_normal((T, H)) * 0.5, dtype=torch.float32, device=dev)

if not done(744) and W.get('q') is not None:
    dh = 128
    Q = x_act @ W['q'].t(); Km_ = x_act @ W['k'].t(); V = x_act @ W['v'].t()
    Qq = qmm(x_act, W['q']); Kq = qmm(x_act, W['k']); Vq = qmm(x_act, W['v'])
    logits = Q[:, :dh] @ Km_[:, :dh].t() / np.sqrt(dh); logits_q = Qq[:, :dh] @ Kq[:, :dh].t() / np.sqrt(dh)
    att = torch.softmax(logits, dim=-1); att_q = torch.softmax(logits_q, dim=-1)
    vpath = att @ V[:, :dh]; vpath_q = att_q @ Vq[:, :dh]
    el = (logits_q - logits); ev = (vpath_q - vpath)
    R['744'] = {'logit_rel_err': float(el.norm() / logits.norm()), 'valuepath_rel_err': float(ev.norm() / vpath.norm()),
                'note': 'single head slice dh=128, real Wq/Wk/Wv layer 10, synthetic activations'}
    prog(f"744: {R['744']}")

if not done(745) and W.get('gate') is not None:
    up = x_act @ W['up'].t(); up_q = qmm(x_act, W['up'])
    hdim = up.shape[1]
    h = torch.tensor(rng.standard_normal((T, hdim)) * 0.5, dtype=torch.float32, device=dev)
    dn = h @ W['down'].t(); dn_q = qmm(h, W['down'])
    R['745'] = {'up_rel_err': float((up_q - up).norm() / up.norm()), 'down_rel_err': float((dn_q - dn).norm() / dn.norm()),
                'up_tail_p99': float(np.percentile((up_q - up).abs().cpu().numpy(), 99)),
                'down_tail_p99': float(np.percentile((dn_q - dn).abs().cpu().numpy(), 99))}
    prog(f"745: {R['745']}")

# block-stack proxy used by 746/811/812/813/814/815/850: chain of real down/gate matrices sliced square
def stack_mats():
    mats = []
    for layer in (2, 6, 10, 14, 18, 22, 26, 30):
        try:
            _, arr, _ = load_t('down_proj', layer)
            Wt = to_dev(arr)
            d = min(Wt.shape[0], Wt.shape[1], 1024)
            mats.append(Wt[:d, :d] / np.sqrt(d))
        except Exception: pass
    return mats
MATS = stack_mats()
def run_stack(x, mats, errfn=None):
    ref = x
    for i, Wm in enumerate(mats):
        ref = ref @ Wm.t()
        if errfn: ref = errfn(ref, i)
    return ref
def fp8_stack(x, mats, fmt=E4):
    y = x
    for Wm in mats: y = qmm(y, Wm, fmt)
    return y
if not done('stackprobe'):
    R['stackprobe'] = {'n_mats': len(MATS), 'dim': int(MATS[0].shape[0]) if MATS else 0}
    prog(f"stack: {R['stackprobe']}")
if MATS:
    d = MATS[0].shape[0]
    xs = torch.tensor(rng.standard_normal((64, d)) * 0.5, dtype=torch.float32, device=dev)
    ref = run_stack(xs, MATS)
    if not done(746):
        rows = []
        for s in range(12):
            x1 = torch.tensor(rng.standard_normal((64, d)) * 0.5, dtype=torch.float32, device=dev)
            r1 = run_stack(x1, MATS); q1 = fp8_stack(x1, MATS)
            e = (q1 - r1)
            flips = int((r1.argmax(dim=1) != q1.argmax(dim=1)).sum())
            rows.append({'mean_abs': float(e.abs().mean()), 'max_abs': float(e.abs().max()), 'flips': flips})
        ma = np.array([r['mean_abs'] for r in rows]); mx = np.array([r['max_abs'] for r in rows]); fl = np.array([r['flips'] for r in rows])
        R['746'] = {'corr_flips_vs_mean': float(np.corrcoef(ma, fl)[0, 1]), 'corr_flips_vs_max': float(np.corrcoef(mx, fl)[0, 1]),
                    'flip_rate_mean': float(fl.mean() / 64)}
        prog(f"746: {R['746']}")
    if not done(850):
        def stack_mode(fmt, mode):
            y = xs
            for Wm in MATS:
                if mode == 'tensor':
                    y = qmm(y, Wm, fmt)
                else:  # per-row emulation via dequant
                    sx = (y.abs().max(dim=1, keepdim=True).values / (448.0 if fmt == E4 else 57344.0)).clamp(min=1e-12)
                    sw = (Wm.abs().max(dim=1, keepdim=True).values / (448.0 if fmt == E4 else 57344.0)).clamp(min=1e-12)
                    y = (y / sx).to(fmt).float() * sx @ ((Wm / sw).to(fmt).float() * sw).t()
            return y
        r = run_stack(xs, MATS)
        res = {}
        for tag, fmt, mode in (('e4m3_tensor', E4, 'tensor'), ('e5m2_tensor', E5, 'tensor'), ('e5m2_row', E5, 'row'), ('e4m3_row', E4, 'row')):
            y = stack_mode(fmt, mode)
            res[tag] = {'mean_abs_err': float((y - r).abs().mean()), 'rel_err': float((y - r).norm() / r.norm()),
                        'flips': int((y.argmax(dim=1) != r.argmax(dim=1)).sum())}
        R['850'] = res
        prog(f'850: {res}')
    if not done(812):
        base_err = float((fp8_stack(xs, MATS) - ref).norm() / ref.norm())
        per_layer = []
        ref_e = (fp8_stack(xs, MATS) - ref)
        target = float(ref_e.abs().mean())
        for li in range(len(MATS)):
            def inj(y, i, li=li, target=target):
                if i == li:
                    g = torch.tensor(rng.standard_normal(tuple(y.shape)), dtype=torch.float32, device=dev)
                    g = g * (target / g.abs().mean())
                    return y + g
                return y
            out_i = run_stack(xs, MATS, inj)
            # task proxy: argmax agreement with clean ref
            per_layer.append({'layer': li, 'rel_out_err': float((out_i - ref).norm() / ref.norm()),
                              'flips': int((out_i.argmax(dim=1) != ref.argmax(dim=1)).sum())})
        R['812'] = {'natural_fp8_rel_err': base_err, 'per_layer': per_layer}
        prog(f"812: {R['812']}")
    if not done(813):
        # shaped vs gaussian vs uniform noise at matched variance, injected at every layer
        ref_e = (fp8_stack(xs, MATS) - ref)
        var_t = float(ref_e.var())
        res = {}
        pool = ref_e.cpu().numpy().ravel()
        for tag in ('shaped', 'gaussian', 'uniform'):
            def mk(shape, tag=tag):
                if tag == 'shaped': return torch.tensor(rng.choice(pool, size=shape), dtype=torch.float32, device=dev)
                if tag == 'gaussian': return torch.tensor(rng.standard_normal(shape), dtype=torch.float32, device=dev) * np.sqrt(var_t)
                return torch.tensor(rng.uniform(-1, 1, shape), dtype=torch.float32, device=dev) * np.sqrt(3 * var_t)
            def inj(y, i, mk=mk): return y + mk(tuple(y.shape))
            o = run_stack(xs, MATS, inj)
            res[tag] = {'rel_out_err': float((o - ref).norm() / ref.norm()), 'flips': int((o.argmax(dim=1) != ref.argmax(dim=1)).sum())}
        res['real_fp8'] = {'rel_out_err': float(ref_e.norm() / ref.norm()), 'flips': int(((fp8_stack(xs, MATS)).argmax(dim=1) != ref.argmax(dim=1)).sum())}
        R['813'] = res; R['814'] = {'gaussian_vs_fp8_flips': [res['gaussian']['flips'], res['real_fp8']['flips']]}
        R['815'] = {'uniform_vs_fp8_flips': [res['uniform']['flips'], res['real_fp8']['flips']]}
        prog(f'813: {res}')

if not done(807):
    # synthetic experts: 8 experts, per-expert scales vs one shared scale; popular vs rare by routing counts
    dex = 512
    experts = [torch.tensor(rng.standard_normal((dex, dex)) * (0.02 * (1 + i * 0.3)), dtype=torch.float32, device=dev) for i in range(8)]
    xin = torch.tensor(rng.standard_normal((256, dex)) * 0.5, dtype=torch.float32, device=dev)
    per, shared = [], []
    allmax = max(float(e.abs().max()) for e in experts)
    for i, Wm in enumerate(experts):
        r_ = xin @ Wm.t()
        q1 = qmm(xin, Wm)
        sx = xin.abs().max() / 448.0; sw = allmax / 448.0
        xq = (xin / sx).to(E4); Wq = (Wm / sw).to(E4)
        q2 = torch._scaled_mm(xq.contiguous(), Wq.t(), scale_a=torch.tensor([float(sx)], device=dev),
                              scale_b=torch.tensor([float(sw)], device=dev), out_dtype=torch.float32)
        per.append(float((q1 - r_).abs().mean())); shared.append(float((q2 - r_).abs().mean()))
    R['807'] = {'per_expert_scale_err': per, 'shared_scale_err': shared,
                'note': 'experts ordered by scale size; routing popularity is orthogonal - rare experts are not special, small-scale experts under a shared scale are'}
    prog(f"807: per={per[:3]} shared={shared[:3]}")
if not done(808):
    # router flips vs margin on synthetic router logits with realistic margins + fp8 quantised router GEMM
    dex = 512; NE = 16
    Wr = torch.tensor(rng.standard_normal((NE, dex)) * 0.05, dtype=torch.float32, device=dev)
    xin = torch.tensor(rng.standard_normal((512, dex)) * 0.5, dtype=torch.float32, device=dev)
    logits = xin @ Wr.t(); logits_q = qmm(xin, Wr)
    top2 = logits.topk(2, dim=1).values; margin = (top2[:, 0] - top2[:, 1]).cpu().numpy()
    flips = (logits.argmax(dim=1) != logits_q.argmax(dim=1)).cpu().numpy()
    bins = np.quantile(margin, np.linspace(0, 1, 6)); rates = []
    for i in range(5):
        m = (margin >= bins[i]) & (margin <= bins[i + 1]); rates.append(float(flips[m].mean()) if m.any() else None)
    R['808'] = {'overall_flip_rate': float(flips.mean()), 'flip_rate_by_margin_quintile': rates,
                'note': 'synthetic router; real-checkpoint router flips measured in EDGE #412/#413 (26.6% of top-8 slots)'}
    prog(f"808: {R['808']}")
if not done(809):
    # KV cache: per-token scales vs one cache-wide scale; error vs position
    S, dh = 256, 128
    Kseq = torch.tensor(rng.standard_normal((S, dh)) * 0.5, dtype=torch.float32, device=dev)
    Vseq = torch.tensor(rng.standard_normal((S, dh)) * 0.5, dtype=torch.float32, device=dev)
    res = {}
    for mode in ('per_token', 'cache_wide'):
        if mode == 'per_token':
            sk = Kseq.abs().max(dim=1, keepdim=True).values / 448.0; sv = Vseq.abs().max(dim=1, keepdim=True).values / 448.0
            Kd = (Kseq / sk).to(E4).float() * sk; Vd = (Vseq / sv).to(E4).float() * sv
        else:
            sk = Kseq.abs().max() / 448.0; sv = Vseq.abs().max() / 448.0
            Kd = (Kseq / sk).to(E4).float() * sk; Vd = (Vseq / sv).to(E4).float() * sv
        res[mode] = {'k_err_first32': float((Kd - Kseq)[:32].abs().mean()), 'k_err_last32': float((Kd - Kseq)[-32:].abs().mean()),
                     'v_err_first32': float((Vd - Vseq)[:32].abs().mean()), 'v_err_last32': float((Vd - Vseq)[-32:].abs().mean())}
    R['809'] = res; prog(f'809: {res}')
if not done(810):
    S, dh = 256, 128
    Q1 = torch.tensor(rng.standard_normal((1, dh)) * 0.5, dtype=torch.float32, device=dev)
    Kseq = torch.tensor(rng.standard_normal((S, dh)) * 0.5, dtype=torch.float32, device=dev)
    sk = Kseq.abs().max(dim=1, keepdim=True).values / 448.0
    Kd = (Kseq / sk).to(E4).float() * sk
    att = (Q1 @ Kseq.t()) / np.sqrt(dh); att_q = (Q1 @ Kd.t()) / np.sqrt(dh)
    e = (att_q - att).abs().cpu().numpy().ravel()
    R['810'] = {'err_pos0': float(e[0]), 'err_pos1': float(e[1]), 'err_mean_rest': float(e[2:].mean()), 'err_max_rest': float(e[2:].max())}
    prog(f"810: {R['810']}")
if not done(811):
    # inject an FP8-sized error at one sequence position in an attention chain; divergence downstream
    S, dh = 128, 128
    Kseq = torch.tensor(rng.standard_normal((S, dh)) * 0.5, dtype=torch.float32, device=dev)
    Vseq = torch.tensor(rng.standard_normal((S, dh)) * 0.5, dtype=torch.float32, device=dev)
    Qs = torch.tensor(rng.standard_normal((S, dh)) * 0.5, dtype=torch.float32, device=dev)
    att = torch.softmax(Qs @ Kseq.t() / np.sqrt(dh), dim=-1)
    base = att @ Vseq
    e_std = float((qmm(Kseq, torch.eye(dh, device=dev)) - Kseq).abs().mean()) if False else 0.02
    res = {}
    for p in (0, 1, 32, 127):
        K2 = Kseq.clone(); K2[p] += torch.tensor(rng.standard_normal(dh) * e_std * 10, dtype=torch.float32, device=dev)
        att2 = torch.softmax(Qs @ K2.t() / np.sqrt(dh), dim=-1)
        out2 = att2 @ Vseq
        res[f'p{p}'] = {'downstream_out_shift_rms': float((out2 - base).pow(2).mean().sqrt()),
                        'shift_at_positions_after': float((out2[p + 1:] - base[p + 1:]).pow(2).mean().sqrt()) if p < 127 else None}
    R['811'] = res; prog(f'811: {res}')
if not done(834):
    res = {}
    for ent, temp in (('low_entropy', 0.3), ('high_entropy', 3.0)):
        lg = torch.tensor(rng.standard_normal((64, 256)) * temp, dtype=torch.float32, device=dev)
        p = torch.softmax(lg, dim=-1)
        for fmt, nm in ((E4, 'e4m3'), (E5, 'e5m2')):
            sp = p.abs().max() / (448.0 if fmt == E4 else 57344.0)
            pq = (p / sp).to(fmt).float() * sp
            res[f'{ent}_{nm}'] = {'prob_l1_err': float((pq - p).abs().sum(dim=-1).mean()),
                                  'rel_err_small_weights': float(((pq - p).abs() / (p + 1e-9))[p < 0.001].mean()) if (p < 0.001).any() else None,
                                  'rel_err_large_weights': float(((pq - p).abs() / (p + 1e-9))[p > 0.05].mean()) if (p > 0.05).any() else None}
    R['834'] = res; R['835'] = {k: {'small': v['rel_err_small_weights'], 'large': v['rel_err_large_weights']} for k, v in res.items()}
    prog(f'834: {res}')
if not done(836):
    # cross-head error correlation: 4 heads sharing the input, separate Wq slices
    if W.get('q') is not None:
        Wq = W['q']; dh = Wq.shape[0] // 4
        errs = []
        for h in range(4):
            Wh = Wq[h * dh:(h + 1) * dh]
            qh = qmm(x_act, Wh); rh = x_act @ Wh.t()
            errs.append((qh - rh).cpu().numpy())
        E = np.stack(errs)
        cs = []
        for i in range(4):
            for j in range(i + 1, 4): cs.append(float(np.corrcoef(E[i].ravel(), E[j].ravel())[0, 1]))
        R['836'] = {'mean_cross_head_corr': float(np.mean(cs)), 'pairs': cs}
        prog(f"836: {R['836']}")
if not done(837):
    res = {}
    for fmt, nm in ((E4, 'e4m3'), (E5, 'e5m2')):
        lg = torch.tensor(rng.standard_normal((256, 1000)) * 2.0, dtype=torch.float32, device=dev)
        mx = 448.0 if fmt == E4 else 57344.0
        s = lg.abs().max() / mx
        lq = (lg / s).to(fmt).float() * s
        p = torch.softmax(lg, dim=-1); pq = torch.softmax(lq, dim=-1)
        H = -(p * p.clamp(min=1e-12).log()).sum(-1); Hq = -(pq * pq.clamp(min=1e-12).log()).sum(-1)
        res[nm] = {'entropy_shift_mean': float((Hq - H).mean()), 'entropy_shift_std': float((Hq - H).std())}
    R['837'] = res; prog(f'837: {res}')
if not done(841):
    # rare vs typical inputs under one distribution: mixture with a rare far cluster
    mix = np.concatenate([rng.standard_normal((900, 256)) * 0.5, rng.standard_normal((100, 256)) * 0.5 + 3.0])
    Xm = torch.tensor(mix, dtype=torch.float32, device=dev)
    Wm = torch.tensor(rng.standard_normal((256, 256)) * 0.06, dtype=torch.float32, device=dev)
    e = (qmm(Xm, Wm) - Xm @ Wm.t()).abs().cpu().numpy()
    R['841'] = {'typical_mean_err': float(e[:900].mean()), 'rare_mean_err': float(e[900:].mean()),
                'typical_p999': float(np.percentile(e[:900], 99.9)), 'rare_p999': float(np.percentile(e[900:], 99.9))}
    prog(f"841: {R['841']}")
if not done(842):
    # fixed token, varying context: spread of the token's attention output error
    dh = 128; tok = torch.tensor(rng.standard_normal((1, dh)) * 0.5, dtype=torch.float32, device=dev)
    outs = []
    for s in range(16):
        ctx = torch.tensor(rng.standard_normal((64, dh)) * 0.5, dtype=torch.float32, device=dev)
        Kfull = torch.cat([tok, ctx], 0); Vfull = torch.cat([tok, ctx], 0)
        a = torch.softmax(tok @ Kfull.t() / np.sqrt(dh), dim=-1)
        o = a @ Vfull
        sk = Kfull.abs().max(dim=1, keepdim=True).values / 448.0; sv = Vfull.abs().max(dim=1, keepdim=True).values / 448.0
        Kd = (Kfull / sk).to(E4).float() * sk; Vd = (Vfull / sv).to(E4).float() * sv
        aq = torch.softmax(tok @ Kd.t() / np.sqrt(dh), dim=-1)
        oq = aq @ Vd
        outs.append(float((oq - o).abs().mean()))
    R['842'] = {'context_error_mean': float(np.mean(outs)), 'context_error_std': float(np.std(outs)),
                'context_error_max': float(np.max(outs)), 'cv': float(np.std(outs) / np.mean(outs))}
    prog(f"842: {R['842']}")
if not done(844):
    lg = torch.tensor(rng.standard_normal((512, 1000)) * 2.5, dtype=torch.float32, device=dev)
    s = lg.abs().max() / 448.0; lq = (lg / s).to(E4).float() * s
    p = torch.softmax(lg, dim=-1); conf = p.max(dim=1).values.cpu().numpy()
    e = (lq - lg).abs().max(dim=1).values.cpu().numpy()
    qs = np.quantile(conf, np.linspace(0, 1, 6)); rr = []
    for i in range(5):
        m = (conf >= qs[i]) & (conf <= qs[i + 1]); rr.append(float(e[m].mean()))
    R['844'] = {'max_logit_err_by_confidence_quintile': rr, 'corr': float(np.corrcoef(conf, e)[0, 1])}
    prog(f"844: {R['844']}")
if not done(848):
    # catastrophe features: worst 1% outputs vs typical - input norm / max / kurtosis
    X = torch.tensor(rng.standard_normal((512, 256)) * np.exp(rng.standard_normal((512, 1)) * 0.7), dtype=torch.float32, device=dev)
    Wm = torch.tensor(rng.standard_normal((256, 256)) * 0.06, dtype=torch.float32, device=dev)
    e = (qmm(X, Wm) - X @ Wm.t()).abs().cpu().numpy()
    row_err = e.max(axis=1); thr = np.percentile(row_err, 99); worst = row_err >= thr
    Xn = X.cpu().numpy()
    feats = {'row_norm': np.sqrt((Xn ** 2).sum(1)), 'row_max': np.abs(Xn).max(1),
             'row_kurt': ((Xn - Xn.mean(1, keepdims=True)) ** 4).mean(1) / (Xn.var(1) ** 2 + 1e-30)}
    R['848'] = {k: {'worst_mean': float(v[worst].mean()), 'typical_mean': float(v[~worst].mean())} for k, v in feats.items()}
    prog(f"848: {R['848']}")
prog('err_gpu_model COMPLETE')
