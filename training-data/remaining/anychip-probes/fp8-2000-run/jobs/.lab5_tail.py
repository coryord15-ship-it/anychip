
# ================= session 4 SCALE lab5 (sequence simulations) =================
# Machinery: successive 8192-value chunks of the A1 activation pools (same
# convention as session 3's L3). All simulations labelled as such in verdicts.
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
EXCL = ('kq', 'soft', 'cache', 'mask', 'router', 'logits', 'gate', 'prob')
def gen_pool(entries, cap=4_000_000, seed=7):
    parts = [a for nm, a in entries.items()
             if not any(k in nm for k in EXCL) and '|' not in nm]
    x = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    if x.size > cap:
        rng = np.random.default_rng(seed)
        x = x[rng.choice(x.size, cap, replace=False)]
    return x.astype(np.float64)
QW = load_bin(f'{OUTD}/act_qwen4.bin')
GLB = load_bin(f'{OUTD}/act_glimmer_base.bin')
pool_q = gen_pool(QW); pool_g = gen_pool(GLB)
prog(f'pools: qwen {pool_q.size}, glimmer {pool_g.size}')
CH = 8192
def chunks(x, n=200):
    return [x[i * CH:(i + 1) * CH] for i in range(n) if (i + 1) * CH <= x.size]
CQ = chunks(pool_q); CG = chunks(pool_g)
def cerr(x, s):
    return relrms(q_cl(x, s), x)
def dyn_err(x):
    return cerr(x, amax_s(x))
R5 = {}
hist_max = lambda hist: max(hist) if hist else 0.0

# ---------- #172: delayed scaling, empty / zero-seeded history ----------
x0 = CQ[0]
R5['172'] = {'first_step_err_zero_seeded_guard': cerr(x0, 1.0),
             'first_step_err_dynamic': dyn_err(x0),
             'note': 'zero-seeded amax history -> scale guard substitutes 1.0, i.e. unscaled quantisation'}
prog('#172 done')

# ---------- #173: distribution shift recovery (delayed W16) ----------
seq = CQ[:100] + CG[:100]
W = 16
errs, dyns = [], []
for t, x in enumerate(seq):
    hist = [np.abs(c).max() for c in seq[max(0, t - W):t]]
    s = (max(hist) / MF) if hist else 1.0
    errs.append(cerr(x, s)); dyns.append(dyn_err(x))
errs = np.array(errs); dyns = np.array(dyns)
base = dyns[100:].mean()
rec = None
for t in range(100, 200):
    if errs[t] <= 1.05 * dyns[t]:
        rec = t - 100; break
R5['173'] = {'err_at_shift': float(errs[100]), 'dyn_at_shift': float(dyns[100]),
             'steps_to_recover_within_5pct': rec,
             'mean_err_after_shift': float(errs[100:].mean()), 'mean_dyn_after': float(dyns[100:].mean())}
prog('#173 done')

# ---------- #174/#175: NaN / Inf in the amax history ----------
def poison_run(kind, W=16, n=200):
    seq = CQ[:n]
    amaxes = np.array([np.abs(c).max() for c in seq])
    bad = 50
    amaxes[bad] = np.nan if kind == 'nan' else np.inf
    out_max, out_mean = [], []
    for t in range(n):
        h = amaxes[max(0, t - W):t]
        smax = np.max(h) if h.size else 0.0
        smean = np.mean(h) if h.size else 0.0
        out_max.append(cerr(seq[t], smax / MF) if np.isfinite(smax) and smax > 0 else (1.0 if smax == np.inf else float('nan')))
        out_mean.append(cerr(seq[t], smean / MF) if np.isfinite(smean) and smean > 0 else (1.0 if smean == np.inf else float('nan')))
    def persist(out):
        # steps after the poisoned chunk enters history during which error is corrupted (>2x dynamic or nan)
        cnt = 0
        for t in range(bad + 1, n):
            e, d = out[t], dyn_err(seq[t])
            if not np.isfinite(e) or e > 2 * d:
                cnt += 1
            else:
                break
        return cnt
    return {'max_history_persistence_steps': persist(out_max), 'mean_history_persistence_steps': persist(out_mean),
            'window': W}
R5['174'] = poison_run('nan')
R5['175'] = poison_run('inf')
prog('#174/#175 done')

# ---------- #176: activation-scale update cadence ----------
dyn_mean = np.mean([dyn_err(c) for c in CQ])
cad = {}
for C in (1, 2, 4, 8, 16, 32, 64):
    es = []
    s = None
    for t, x in enumerate(CQ):
        if t % C == 0:
            s = amax_s(x)
        es.append(cerr(x, s))
    cad[str(C)] = {'mean': float(np.mean(es)), 'worst': float(np.max(es))}
R5['176'] = {'dynamic_mean': float(dyn_mean), 'by_cadence': cad}
prog('#176 done')

# ---------- #177: weight-scale cadence under drift ----------
def drift_run(std_pct, cadence, steps=200, seed=9):
    rng = np.random.default_rng(seed)
    base = GLG.astype(np.float64)
    cur = base.copy()
    s = amax_s(cur)
    es = []
    for t in range(steps):
        if t % cadence == 0:
            s = amax_s(cur)
        es.append(cerr(cur, s))
        cur = cur * np.exp(rng.normal(0, std_pct, size=cur.shape))
    fresh = np.mean([cerr(base, amax_s(base))])
    return float(np.mean(es)), float(np.max(es)), float(fresh)
o177 = {}
for std_pct in (0.001, 0.01):
    for C in (1, 4, 16, 64, 200):
        m, w, f = drift_run(std_pct, C)
        o177[f'std{std_pct}_cad{C}'] = {'mean': m, 'worst': w, 'fresh_mean': f}
R5['177'] = o177
prog('#177 done')

# ---------- #178: frozen KV scales while activations update ----------
try:
    E2 = load_bin(f'{OUTD}/act2_qwen4.bin')
    win = {}
    for key, arr in E2.items():
        if '|W' not in key:
            continue
        base, tag = key.rsplit('|', 1)
        g = 'cache_k' if base.startswith('cache_k') else ('cache_v' if base.startswith('cache_v') else None)
        if g:
            win.setdefault(g, {}).setdefault(int(tag[1:]), []).append(arr)
    o178 = {}
    for g, wd in win.items():
        x0 = np.concatenate(wd[0]); s0 = amax_s(x0)
        rows = []
        for w in range(8):
            xw = np.concatenate(wd[w])
            rows.append({'w': w, 'err_frozen': cerr(xw, s0), 'err_fresh': dyn_err(xw)})
        o178[g] = rows
    R5['178'] = o178
    prog('#178 done')
except Exception as e:
    R5['178'] = {'error': str(e)}
    prog(f'#178 FAILED {e}')

# ---------- #212: running maximum that never decreases ----------
run_max = 0.0
ratios = []
for t, x in enumerate(CQ):
    a = np.abs(x).max()
    run_max = max(run_max, a)
    ratios.append(cerr(x, run_max / MF) / dyn_err(x))
ratios = np.array(ratios)
dbl = int(np.argmax(ratios >= 2.0)) if (ratios >= 2.0).any() else None
R5['212'] = {'first_step_err_ratio_ge_2': dbl, 'final_ratio': float(ratios[-1]),
             'median_ratio': float(np.median(ratios))}
prog('#212 done')

# ---------- #213: running average of amax with spikes ----------
amaxes = np.array([np.abs(c).max() for c in CQ])
med_a = np.median(amaxes)
spike_idx = [t for t in range(len(CQ)) if amaxes[t] > 3 * med_a]
run_avg_err, dyn_spike = [], []
for t, x in enumerate(CQ):
    s = amaxes[:t + 1].mean() / MF
    if t in spike_idx:
        run_avg_err.append(cerr(x, s)); dyn_spike.append(dyn_err(x))
R5['213'] = {'n_spike_chunks': len(spike_idx),
             'mean_err_on_spikes_running_avg': float(np.mean(run_avg_err)) if run_avg_err else None,
             'mean_err_on_spikes_dynamic': float(np.mean(dyn_spike)) if dyn_spike else None}
prog('#213 done')

with open(f'{OUTD}/scale_lab5.json', 'w') as f:
    json.dump(R5, f, indent=1, default=float)
prog(f'LAB5 DONE keys={sorted(R5.keys())}')
