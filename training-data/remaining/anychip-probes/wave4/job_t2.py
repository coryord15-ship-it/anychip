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
OUT = os.path.join(HOME, "wave4-results-t2"); os.makedirs(OUT, exist_ok=True)
jf = open(OUT + '/results.jsonl', 'w')
def emit(row):
    jf.write(json.dumps(row) + '\n'); jf.flush()
    print('[%s] %s' % (time.strftime('%H:%M:%S'), str(row)[:900]), flush=True)

sys.path.insert(0, '/mnt/nvme-stage/our-exl3/doors')
import doors_lib as dl
D = '/mnt/nvme-stage/our-exl3/doors'
NV = '/mnt/nvme-stage'

# 1) replay the encode_src row captured by job T (for #26 planning)
for l in open(os.path.expanduser('~/wave4-results-t/results.jsonl')):
    r = json.loads(l)
    if r.get('phase') == 'encode_src':
        emit({'phase': 'encode_src_replay', 'lines': r['lines']})
# full def list of doors_lib (the earlier grep output was tail-truncated)
defs = [l for l in open(D + '/doors_lib.py').read().splitlines() if l.startswith('def ') or l.startswith('class ')]
emit({'phase': 'doors_lib_defs', 'defs': defs})

# 2) #25 remainder: find the real Glimmer Q3_K_M filename and census it
gdir = NV + '/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF'
emit({'phase': 'ls_glimmer_gguf_dir', 'files': os.listdir(gdir)})
ver, kvs, mtensors, mbase = dl.gguf_read_full(D + '/glimmer/glimmer-master-f16.gguf')
master = set(mtensors.keys())
def census(path, tag):
    ver, kvs, tensors, base = dl.gguf_read_full(path)
    fsize = os.path.getsize(path)
    items = sorted(tensors.items(), key=lambda kv: kv[1][2])
    hist = {}; total_params = 0
    for i, (nm, (dims, ty, off)) in enumerate(items):
        end = items[i + 1][1][2] if i + 1 < len(items) else fsize - base
        n = 1
        for d in dims: n *= d
        total_params += n
        h = hist.setdefault(ty, {'count': 0, 'bytes': 0, 'params': 0})
        h['count'] += 1; h['bytes'] += end - off; h['params'] += n
    emit({'phase': 'p25', 'tag': tag, 'path': path, 'file_bytes': fsize, 'n_tensors': len(tensors),
          'total_params': total_params, 'eff_bpw_vs_params': round(fsize * 8 / max(total_params, 1), 3), 'hist': hist})
    return set(tensors.keys())
for fn in os.listdir(gdir):
    if fn.endswith('.gguf') and 'Q3' in fn:
        names = census(os.path.join(gdir, fn), 'glimmer_q3km')
        missing = sorted(master - names); extra = sorted(names - master)
        emit({'phase': 'p25_diff', 'tag': 'glimmer_q3km', 'n_missing': len(missing), 'missing_vs_master': missing[:40],
              'n_extra': len(extra), 'extra_vs_master': extra[:40]})

# 3) #12 Qwen4 sampling with a LOCAL q8 roundtrip (doors_lib's imports tq_ref, unavailable)
def q8_roundtrip_local(W):
    raw = dl.q8_0_bytes(W)
    n = W.size
    nb = n // 32
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 34)
    scales = b[:, :2].copy().view('<f2').reshape(nb).astype(np.float32)
    q = b[:, 2:].copy().view(np.int8).astype(np.float32)
    dec = (q * scales[:, None]).reshape(-1)
    Wf = np.ascontiguousarray(W, dtype=np.float32).reshape(-1)
    return float(np.linalg.norm(dec - Wf) / np.linalg.norm(Wf))

def tclass(nm):
    for c in ('attn_v', 'attn_k', 'attn_q', 'attn_gate', 'attn_qkv_gate', 'attn_output', 'ffn_down_exps',
              'ffn_gate_exps', 'ffn_up_exps', 'ffn_down_shexp', 'ffn_gate_shexp', 'ffn_up_shexp',
              'ffn_down', 'ffn_gate', 'ffn_up', 'output', 'token_embd'):
        if c in nm: return c
    return 'other'
from collections import defaultdict
qpath = NV + '/models/work/auth-phase2/qwen4-f16.gguf'
ver, kvs, qtensors, qbase = dl.gguf_read_full(qpath)
layers = sorted({int(nm.split('.')[1]) for nm in qtensors if nm.startswith('blk.')})
pick_layers = sorted({0, 1, layers[len(layers) // 2], layers[-1]})
qc = defaultdict(list); qn = 0
for nm, info in qtensors.items():
    if not nm.startswith('blk.'): continue
    lay = int(nm.split('.')[1])
    if lay not in pick_layers: continue
    dims, ty, off = info
    if ty != 'F16': continue
    n = 1
    for d in dims: n *= d
    if n < 100000: continue
    rowlen = dims[0]
    nrows_total = n // rowlen
    rows = 256
    idx = np.linspace(0, nrows_total - 1, rows).astype(np.int64)
    with open(qpath, 'rb') as f:
        chunks = []
        for r in idx:
            f.seek(qbase + off + int(r) * rowlen * 2)
            chunks.append(f.read(rowlen * 2))
    W = np.frombuffer(b''.join(chunks), dtype='<f2').astype(np.float32).reshape(rows, rowlen)
    qc[tclass(nm)].append(q8_roundtrip_local(W))
    qn += 1
    if qn % 12 == 0: print(f"[p12 qwen sampled {qn}]", flush=True)
qsum = {c: round(float(np.mean(v)), 5) for c, v in sorted(qc.items(), key=lambda kv: np.mean(kv[1]))}
emit({'phase': 'p12', 'model': 'qwen4', 'sampled_tensors': qn, 'pick_layers': pick_layers,
      'class_mean_q8_rel_l2_ascending': qsum})
gsum = {'attn_gate': 0.00545, 'ffn_gate': 0.00545, 'ffn_up': 0.00548, 'attn_q': 0.00552, 'ffn_down': 0.00554,
        'output': 0.00555, 'attn_output': 0.00558, 'attn_k': 0.0059, 'attn_v': 0.00607}
shared = [c for c in gsum if c in qsum]
gr = {c: i for i, c in enumerate(sorted(shared, key=lambda c: gsum[c]))}
qr = {c: i for i, c in enumerate(sorted(shared, key=lambda c: qsum[c]))}
emit({'phase': 'p12_rank', 'shared_classes': shared, 'rank_pairs_glimmer_vs_qwen': {c: (gr[c], qr[c]) for c in shared}})
jf.close()
print('T2 DONE', flush=True)
_stop = True
