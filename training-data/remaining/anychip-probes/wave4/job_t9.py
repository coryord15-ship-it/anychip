import threading, time, os, sys, json
try:
    import numpy as np
except ImportError:
    os.execv(os.path.expanduser('~/torch211-venv/bin/python'),
             [os.path.expanduser('~/torch211-venv/bin/python'), os.path.abspath(__file__)])

_stop = False
def heartbeat():
    t0 = time.time()
    while not _stop:
        time.sleep(30); print(f"[hb {int(time.time()-t0)}s]", flush=True)
threading.Thread(target=heartbeat, daemon=True).start()

HOME = os.path.expanduser("~")
OUT = os.path.join(HOME, "wave4-results-t9"); os.makedirs(OUT, exist_ok=True)
jf = open(OUT + '/results.jsonl', 'w')
def emit(row):
    jf.write(json.dumps(row) + '\n'); jf.flush()
    print('[%s] %s' % (time.strftime('%H:%M:%S'), str(row)[:700]), flush=True)

D = '/mnt/nvme-stage/our-exl3/doors'
sys.path.insert(0, D)
import doors_lib as dl
HE = '/mnt/nvme-stage/tools/hot-expert-run'
corpora = ['coding', 'json', 'math', 'prose']

# probe the ffn_down_exps tensor family in one imatrix file
v, k, t, b = dl.gguf_read_full(f'{HE}/imatrix-coding.gguf')
fam = {nm: (list(t[nm][0]), t[nm][1]) for nm in t if nm.startswith('blk.0.ffn_down_exps')}
emit({'phase': 'p13_fam', 'blk0_ffn_down_exps': fam})

def expert_vec(path, lay):
    v, k, t, b = dl.gguf_read_full(path)
    cands = [(nm, t[nm]) for nm in t if nm.startswith(f'blk.{lay}.ffn_down_exps') and nm.endswith('.in_sum')]
    if not cands: return None
    nm, (dims, ty, off) = cands[0]
    n = 1
    for d in dims: n *= d
    arr = np.frombuffer(dl.read_raw(path, b, off, n * 4), dtype='<f4').astype(np.float64)
    # dims in ne order; find the axis of length 256 (experts) in numpy-reversed order
    nd = tuple(reversed(dims))
    if 256 not in nd: return None
    a = arr.reshape(nd)
    ax = nd.index(256)
    return a.sum(axis=tuple(i for i in range(a.ndim) if i != ax))

vecs = {}
for c in corpora:
    per = {}
    vv, kk, tt, bb = dl.gguf_read_full(f'{HE}/imatrix-{c}.gguf')
    lays = sorted({int(nm.split('.')[1]) for nm in tt if 'ffn_down_exps' in nm and nm.endswith('.in_sum')})
    for lay in lays:
        vec = expert_vec(f'{HE}/imatrix-{c}.gguf', lay)
        if vec is not None and vec.shape == (256,): per[lay] = vec
    vecs[c] = per
    emit({'phase': 'p13_vecs', 'corpus': c, 'layers': len(per)})

def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])

pairs = {}
for i in range(len(corpora)):
    for j in range(i + 1, len(corpora)):
        c1, c2 = corpora[i], corpora[j]
        common = sorted(set(vecs[c1]) & set(vecs[c2]))
        if not common: continue
        ss = [spearman(vecs[c1][l], vecs[c2][l]) for l in common]
        pairs[f'{c1}~{c2}'] = round(float(np.mean(ss)), 4)
        emit({'phase': 'p13_pair', 'pair': f'{c1}~{c2}', 'layers': len(common),
              'mean_spearman': pairs[f'{c1}~{c2}'], 'min_layer': round(float(np.min(ss)), 4)})
vals = list(pairs.values())
emit({'phase': 'p13_summary', 'cross_corpus_mean_spearman': round(float(np.mean(vals)), 4) if vals else None, 'pairs': pairs})

# fallback/complement: layer-summary correlation from agg-results.json
agg = json.load(open(f'{HE}/agg-results.json'))['classes']
cls = list(agg.keys())
emit({'phase': 'p13_agg_classes', 'classes': cls})
for metric in ('effective_experts', 'gini', 'hottest_share'):
    for i in range(len(cls)):
        for j in range(i + 1, len(cls)):
            c1, c2 = cls[i], cls[j]
            L1 = agg[c1]['layers']; L2 = agg[c2]['layers']
            common = sorted(set(L1) & set(L2), key=int)
            a = np.array([L1[l][metric] for l in common]); b2 = np.array([L2[l][metric] for l in common])
            emit({'phase': 'p13_aggcorr', 'metric': metric, 'pair': f'{c1}~{c2}', 'layers': len(common),
                  'pearson': round(float(np.corrcoef(a, b2)[0, 1]), 4)})
jf.close()
print('T9 DONE', flush=True)
_stop = True
