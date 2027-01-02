
# ================= session 4 SCALE lab4b (activation-side) =================
import struct
OUTD = os.path.expanduser('~/fp8-2000-run-out')
def load_bin(path):
    entries = {}
    with open(path, 'rb') as f:
        n = struct.unpack('<I', f.read(4))[0]
        for _ in range(n):
            nl = struct.unpack('<H', f.read(2))[0]
            name = f.read(nl).decode()
            struct.unpack('<Q Q', f.read(16))
            nr = struct.unpack('<I', f.read(4))[0]
            entries[name] = np.frombuffer(f.read(4 * nr), dtype=np.float32).copy()
    return entries
SUFFIX = re.compile(r'\s*\((view|permuted|reshaped|transposed)\)\s*$')
def parse_name(name):
    n = name
    while SUFFIX.search(n):
        n = SUFFIX.sub('', n)
    m = re.match(r'^(.*)-(\d+)$', n)
    return (m.group(1), int(m.group(2))) if m else (n, None)
QW = load_bin(f'{OUTD}/act_qwen4.bin')
GLB = load_bin(f'{OUTD}/act_glimmer_base.bin')
prog(f'entries qwen {len(QW)} glimmer {len(GLB)}')
print('NAMES moe/router/kq:', [k for k in QW if any(t in k for t in ('moe', 'router', 'kq', 'soft', 'swiglu'))][:20], flush=True)
EXCL = ('kq', 'soft', 'cache', 'mask', 'router', 'logits', 'gate', 'prob')
def gen_pool(entries, cap=4_000_000, seed=7):
    parts = [a for nm, a in entries.items() if not any(k in nm for k in EXCL)]
    x = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    if x.size > cap:
        rng = np.random.default_rng(seed)
        x = x[rng.choice(x.size, cap, replace=False)]
    return x.astype(np.float64)
pool_q = gen_pool(QW)
R4 = {}

# ---------- #188: sparse (top-10% masked) activation pool ----------
rows = pool_q[: (pool_q.size // 4096) * 4096].reshape(-1, 4096)
thr = np.percentile(np.abs(rows), 90, axis=1, keepdims=True)
mask = np.abs(rows) >= thr
nz = rows[mask]
R4['188'] = {'nonzero_share': float(mask.mean()),
             'err_tensor_nonzeros': relrms(q_cl(nz, amax_s(rows)), nz),
             'err_block32_nonzeros': block_flat_err(rows, 32)[0] if False else None}
# block-32 error restricted to nonzeros: recompute directly
xf = rows.ravel()
n32 = (xf.size // 32) * 32
xb = xf[:n32].reshape(-1, 32)
am = np.abs(xb).max(axis=1, keepdims=True)
sb = np.where(am > 0, am / MF, 1.0)
db = np.clip(E4M3.q(xb / sb) * sb, -MF * sb, MF * sb)
mb = mask.ravel()[:n32].reshape(-1, 32)
R4['188']['err_block32_nonzeros'] = float(np.sqrt(((db - xb)[mb] ** 2).sum() / (xb[mb] ** 2).sum()))
prog('#188 done')

# ---------- #193: gated-unit scale (post-activation range) ----------
post_names = [k for k in QW if 'swiglu' in k or 'ffn_gate_par' in k]
if post_names:
    post = gen_pool({k: QW[k] for k in post_names}, cap=1_000_000)
    gate_names = [k for k in QW if k.startswith('ffn_gate-')]
    pre = gen_pool({k: QW[k] for k in gate_names}, cap=1_000_000) if gate_names else pool_q
    src = 'capture'
else:
    rng = np.random.default_rng(8)
    g_ = pool_q[:1_000_000]; u_ = pool_q[1_000_000:2_000_000]
    silu = g_ / (1 + np.exp(-g_))
    post = silu * u_
    pre = g_
    src = 'simulation (silu(g)*u over pool slices)'
e_own = relrms(q_cl(post, amax_s(post)), post)
e_pre = relrms(q_cl(post, amax_s(pre)), post)
R4['193'] = {'source': src, 'err_own_scale': e_own, 'err_pre_activation_scale': e_pre,
             'change': e_pre - e_own}
prog('#193 done')

# ---------- #194: residual addition rescaling ----------
rng = np.random.default_rng(12)
def pick_pool(entries, base):
    arrs = [a for nm, a in entries.items() if parse_name(nm)[0] == base]
    return np.concatenate(arrs).astype(np.float64) if arrs else np.zeros(0)
x1 = pick_pool(QW, 'attn_norm'); x2 = pick_pool(QW, 'ffn_norm')
m = min(x1.size, x2.size, 1_000_000)
x1, x2 = x1[:m], x2[:m]
truth = x1 + x2
s1, s2 = amax_s(x1), amax_s(x2)
q1, q2 = q_cl(x1, s1), q_cl(x2, s2)
summ = q1 + q2
pol = {'fresh_amax_of_sum': amax_s(truth), 'branch1_scale': s1,
       'max_branch_scale': max(s1, s2), 'rms_matched': float(np.sqrt(s1 ** 2 + s2 ** 2))}
R4['194'] = {k: relrms(q_cl(summ, sv), truth) for k, sv in pol.items()}
prog('#194 done')

# ---------- #195/#196: residual stream scale propagation ----------
def layer_pool(entries, base, layer):
    arrs = [a for nm, a in entries.items() if parse_name(nm) == (base, layer)]
    return np.concatenate(arrs).astype(np.float64) if arrs else None
rng = np.random.default_rng(13)
x0 = layer_pool(QW, 'ffn_norm', 0)
if x0 is not None and x0.size >= 8192:
    cur = rng.choice(x0, size=8192, replace=False)
    shadow = cur.copy()
    s0 = amax_s(cur)
    carried = q_cl(cur, s0)
    ef, ec = [], []
    for l in range(1, 40):
        dl = layer_pool(QW, 'ffn_norm', l)
        if dl is None or dl.size < 8192:
            continue
        delta = rng.choice(dl, size=8192, replace=False)
        shadow = shadow + delta
        fresh = q_cl(shadow, amax_s(shadow))
        carried = q_cl(carried + delta, s0)
        ef.append(relrms(fresh, shadow)); ec.append(relrms(carried, shadow))
    ef = np.array(ef); ec = np.array(ec)
    cross = int(np.argmax(ec > 2 * ef)) if (ec > 2 * ef).any() else None
    cross_base = int(np.argmax(ec > 0.0265)) if (ec > 0.0265).any() else None
    R4['195'] = {'layers': len(ef), 'err_fresh_first': float(ef[0]), 'err_fresh_last': float(ef[-1]),
                 'err_carried_first': float(ec[0]), 'err_carried_last': float(ec[-1]),
                 'growth_per_layer_carried': float((ec[-1] - ec[0]) / max(len(ec) - 1, 1))}
    R4['196'] = {'layers_until_carried_gt_2x_fresh': cross,
                 'layers_until_carried_gt_baseline_0.0265': cross_base}
else:
    R4['195'] = {'error': 'ffn_norm layer pools unavailable'}
    R4['196'] = {'error': 'ffn_norm layer pools unavailable'}
prog('#195/#196 done')

# ---------- #197/#198/#186: attention stages (toy model over captured pools) ----------
kq_post = [k for k in QW if 'soft' in k]
kq_pre = [k for k in QW if 'kq' in k and 'soft' not in k]
probs_pool = gen_pool({k: QW[k] for k in kq_post}, cap=1_000_000) if kq_post else None
kv_pool = gen_pool({k: QW[k] for k in QW if k.startswith('cache_v')}, cap=1_000_000)
kk_pool = gen_pool({k: QW[k] for k in QW if k.startswith('cache_k')}, cap=1_000_000)
if kq_pre:
    pre_pool = gen_pool({k: QW[k] for k in kq_pre}, cap=1_000_000)
    R4['197'] = {'source': 'capture',
                 'pre_tensor_err': tensor_err(pre_pool), 'pre_block32_err': block_flat_err(pre_pool, 32)[0],
                 'post_tensor_err_e4m3': tensor_err(probs_pool),
                 'post_tensor_err_e5m2': float(relrms(np.clip(E5M2.q(probs_pool / (np.abs(probs_pool).max() / E5M2.max_finite)) * (np.abs(probs_pool).max() / E5M2.max_finite), -E5M2.max_finite * (np.abs(probs_pool).max() / E5M2.max_finite), E5M2.max_finite * (np.abs(probs_pool).max() / E5M2.max_finite)), probs_pool))}
else:
    R4['197'] = {'source': 'no pre-softmax tensor in capture',
                 'post_tensor_err_e4m3': tensor_err(probs_pool) if probs_pool is not None else None}
prog('#197 done')
# toy attention: 64 trials, seq 256, head_dim 128
rng = np.random.default_rng(14)
def toy_trials(mode):
    errs = []
    for _ in range(64):
        V = rng.choice(kv_pool, size=(256, 128))
        K = rng.choice(kk_pool, size=(256, 128))
        q = rng.choice(pool_q, size=(128,))
        p = rng.choice(probs_pool, size=256)
        p = np.abs(p); p = p / p.sum()
        out = p @ V
        if mode == 'P':
            pq = q_cl(p, amax_s(p))
            errs.append(relrms(pq @ V, out))
        elif mode == 'V':
            Vq = q_cl(V, amax_s(V))
            errs.append(relrms(p @ Vq, out))
        elif mode == 'K':
            Kq = q_cl(K, amax_s(K))
            sc = (Kq @ q) / np.sqrt(128)
            pq = np.exp(sc - sc.max()); pq = pq / pq.sum()
            errs.append(relrms(pq @ V, out))
        elif mode == 'Kb':
            Kb = K.reshape(256, 4, 32)
            sb = np.abs(Kb).max(axis=2, keepdims=True); sb = np.where(sb > 0, sb / MF, 1.0)
            Kq = np.clip(E4M3.q(Kb / sb) * sb, -MF * sb, MF * sb).reshape(256, 128)
            sc = (Kq @ q) / np.sqrt(128)
            pq = np.exp(sc - sc.max()); pq = pq / pq.sum()
            errs.append(relrms(pq @ V, out))
        elif mode == 'Vb':
            Vb = V.reshape(256, 4, 32)
            sb = np.abs(Vb).max(axis=2, keepdims=True); sb = np.where(sb > 0, sb / MF, 1.0)
            Vq = np.clip(E4M3.q(Vb / sb) * sb, -MF * sb, MF * sb).reshape(256, 128)
            errs.append(relrms(p @ Vq, out))
    return float(np.median(errs))
if probs_pool is not None and kv_pool.size and kk_pool.size:
    R4['198'] = {'err_quantise_P': toy_trials('P'), 'err_quantise_V': toy_trials('V')}
    R4['186'] = {'err_K_tensor': toy_trials('K'), 'err_K_block32': toy_trials('Kb'),
                 'err_V_tensor': toy_trials('V'), 'err_V_block32': toy_trials('Vb'),
                 'note': 'toy attention over captured pools; equal budget = block-32 on one side vs per-tensor on the other'}
prog('#198/#186 done')

# ---------- #202/#203: router on real tokens (layer 24 full save + F16 gate_inp) ----------
try:
    X24 = np.frombuffer(open(f'{OUTD}/act_qwen4_full_ffn_norm-24.f32', 'rb').read(),
                        dtype=np.float32).astype(np.float64).reshape(256, 4096)
    WG, wg_dims, _ = load_qwen4_flat('blk.24.ffn_gate_inp.weight', 1048576)
    WGr = WG.astype(np.float64).reshape(4096, 256)
    logits = X24 @ WGr
    def topk_agree(Lq, L, k=8):
        a = np.argpartition(-L, k, axis=1)[:, :k]
        b = np.argpartition(-Lq, k, axis=1)[:, :k]
        inter = np.array([len(set(a[i]) & set(b[i])) for i in range(L.shape[0])])
        return float((inter / k).mean())
    def flip_rate(Lq, L, k=8):
        a = np.array([set(np.argpartition(-L[i], k)[:k]) for i in range(L.shape[0])])
        b = np.array([set(np.argpartition(-Lq[i], k)[:k]) for i in range(Lq.shape[0])])
        return float(np.mean([1 - len(a[i] & b[i]) / k for i in range(L.shape[0])]))
    # #203: quantise the logits themselves
    lq_t = q_cl(logits, amax_s(logits))
    lb = logits.reshape(256, -1)
    lq_b = block_flat_err(logits, 32)
    R4['203'] = {'agreement_tensor_scale': topk_agree(lq_t, logits),
                 'logits_block32_err': lq_b[0], 'logits_tensor_err': tensor_err(logits)}
    # #202: quantise the router input at two granularities
    x_t = q_cl(X24, amax_s(X24))
    xb = X24.reshape(256, 128, 32)
    sb = np.abs(xb).max(axis=2, keepdims=True); sb = np.where(sb > 0, sb / MF, 1.0)
    x_b = np.clip(E4M3.q(xb / sb) * sb, -MF * sb, MF * sb).reshape(256, 4096)
    R4['202'] = {'flip_rate_input_tensor_scale': flip_rate(x_t @ WGr, logits),
                 'flip_rate_input_block32': flip_rate(x_b @ WGr, logits)}
    prog('#202/#203 done')
except Exception as e:
    R4['202'] = {'error': str(e)}; R4['203'] = {'error': str(e)}
    prog(f'#202/#203 FAILED {e}')

# ---------- #217/#218/#219: gradient-side simulations ----------
rng = np.random.default_rng(15)
n = 1_000_000
t3 = rng.standard_t(3, size=n) * (pool_q.std() / np.sqrt(3.0))
lap = rng.laplace(0, pool_q.std() / np.sqrt(2.0), size=n)
def curve(x):
    return {'tensor': tensor_err(x), 'block128': block_flat_err(x, 128)[0], 'block32': block_flat_err(x, 32)[0]}
R4['217'] = {'student_t3': curve(t3), 'laplace': curve(lap), 'activations_pool': curve(pool_q[:n])}
s_act = amax_s(pool_q)
R4['218'] = {'grad_own_scale_err': tensor_err(t3),
             'grad_with_activation_scale_err': relrms(q_cl(t3, s_act), t3),
             'activation_scale': s_act, 'grad_own_scale': amax_s(t3)}
CH = 8192
CQ = [pool_q[i * CH:(i + 1) * CH] for i in range(200)]
ls_act = np.log2([amax_s(c) for c in CQ])
gch = []
for i, c in enumerate(CQ):
    gain = np.exp(rng.normal(0, 0.5)) * (8.0 if i % 25 == 24 else 1.0)
    gch.append(c * gain)
ls_grad = np.log2([amax_s(c) for c in gch])
R4['219'] = {'activation_log2scale_std': float(ls_act.std()), 'activation_max_jump': float(np.abs(np.diff(ls_act)).max()),
             'gradproxy_log2scale_std': float(ls_grad.std()), 'gradproxy_max_jump': float(np.abs(np.diff(ls_grad)).max())}
prog('#217/#218/#219 done')

with open(f'{OUTD}/scale_lab4b.json', 'w') as f:
    json.dump(R4, f, indent=1, default=float)
prog(f'LAB4B DONE keys={sorted(R4.keys())}')
