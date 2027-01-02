import subprocess, threading, time, os, sys, json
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
OUT = os.path.join(HOME, "wave4-results-t8"); os.makedirs(OUT, exist_ok=True)
jf = open(OUT + '/results.jsonl', 'w')
def emit(row):
    jf.write(json.dumps(row) + '\n'); jf.flush()
    print('[%s] %s' % (time.strftime('%H:%M:%S'), str(row)[:700]), flush=True)

D = '/mnt/nvme-stage/our-exl3/doors'
NV = '/mnt/nvme-stage'
sys.path.insert(0, D)
sys.path.insert(0, '/mnt/nvme-stage/our-exl3/step1b')
import doors_lib as dl
import step1b_lib as lib
CB = np.load('/mnt/nvme-stage/our-exl3/codebook/codebook_trellis_shared_had.npy')

qv, qk, qt, qb = dl.gguf_read_full(NV + '/models/work/auth-phase2/qwen4-f16.gguf')
emit({'phase': 'qwen_names', 'blk0': sorted(nm for nm in qt if nm.startswith('blk.0.')),
      'blk20_ffn': sorted(nm for nm in qt if nm.startswith('blk.20.ffn'))})

def encode_grade(W, tag):
    t0 = time.time()
    What = dl.encode_matrix(np.ascontiguousarray(W, dtype=np.float32), CB, lib)
    rl = float(np.linalg.norm(What - W) / np.linalg.norm(W))
    emit({'phase': 'p26', 'tensor': tag, 'shape': list(W.shape), 'rel_l2_shared_book': round(rl, 5),
          'seconds': round(time.time() - t0, 1)})

for nm in ('blk.0.attn_qkv_gate.weight', 'blk.20.attn_qkv_gate.weight', 'blk.20.ffn_gate_shexp.weight'):
    if nm in qt:
        W = dl.read_f16_any(NV + '/models/work/auth-phase2/qwen4-f16.gguf', qb, qt[nm])
        encode_grade(W[:512], 'qwen4:' + nm)
nm = 'blk.20.ffn_down_exps.weight'
if nm in qt:
    W3 = dl.read_f16_any(NV + '/models/work/auth-phase2/qwen4-f16.gguf', qb, qt[nm])
    emit({'phase': 'p26_exps_shape', 'tensor': nm, 'shape': list(W3.shape)})
    encode_grade(W3[0][:512], 'qwen4:' + nm + '[exp0]')

# ---------------- #13 heat persistence across corpora ----------------
HE = '/mnt/nvme-stage/tools/hot-expert-run'
corpora = ['coding', 'json', 'math', 'prose']
vecs = {}
for c in corpora:
    p = f'{HE}/imatrix-{c}.gguf'
    v, k, t, b = dl.gguf_read_full(p)
    if c == 'coding':
        emit({'phase': 'p13_probe', 'n_tensors': len(t),
              'sample': {nm: (list(t[nm][0]), t[nm][1]) for nm in list(t)[:4]}})
    per_layer = {}
    for nm, (dims, ty, off) in t.items():
        if 'ffn_down_exps' not in nm: continue
        lay = int(nm.split('.')[1])
        n = 1
        for d in dims: n *= d
        raw = dl.read_raw(p, b, off, n * 4)
        arr = np.frombuffer(raw, dtype='<f4').astype(np.float64)
        per_layer[lay] = arr if n == 256 else arr.reshape(-1, 256).sum(axis=0)
    vecs[c] = per_layer
    emit({'phase': 'p13_vecs', 'corpus': c, 'layers': len(per_layer),
          'layer0_total': round(float(per_layer[0].sum()), 1) if 0 in per_layer else None})

def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])

pairs = {}
for i in range(len(corpora)):
    for j in range(i + 1, len(corpora)):
        c1, c2 = corpora[i], corpora[j]
        common = sorted(set(vecs[c1]) & set(vecs[c2]))
        ss = [spearman(vecs[c1][l], vecs[c2][l]) for l in common]
        pairs[f'{c1}~{c2}'] = round(float(np.mean(ss)), 4) if ss else None
        emit({'phase': 'p13_pair', 'pair': f'{c1}~{c2}', 'layers': len(common), 'mean_spearman': pairs[f'{c1}~{c2}'],
              'min_layer': round(float(np.min(ss)), 4) if ss else None})
vals = [v for v in pairs.values() if v is not None]
emit({'phase': 'p13_summary', 'cross_corpus_mean_spearman': round(float(np.mean(vals)), 4) if vals else None, 'pairs': pairs})
jf.close()
print('T8 DONE', flush=True)
_stop = True
