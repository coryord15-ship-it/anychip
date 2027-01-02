import subprocess, threading, time, os, sys, json, struct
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
OUT = os.path.join(HOME, "wave4-results-t"); os.makedirs(OUT, exist_ok=True)
jf = open(OUT + '/results.jsonl', 'w')
def emit(row):
    jf.write(json.dumps(row) + '\n'); jf.flush()
    print('[%s] %s' % (time.strftime('%H:%M:%S'), str(row)[:600]), flush=True)

sys.path.insert(0, '/mnt/nvme-stage/our-exl3/doors')
import doors_lib as dl

D = '/mnt/nvme-stage/our-exl3/doors'
NV = '/mnt/nvme-stage'

# encode_matrix source (for the #26 follow-up)
src = open(D + '/doors_lib.py').read().splitlines()
emit({'phase': 'encode_src', 'lines': '\n'.join(src[124:262])})

# ---------------- #25 GGUF census ----------------
def census(path, tag):
    ver, kvs, tensors, base = dl.gguf_read_full(path)
    fsize = os.path.getsize(path)
    items = sorted(tensors.items(), key=lambda kv: kv[1][2])
    hist = {}
    total_params = 0
    for i, (nm, (dims, ty, off)) in enumerate(items):
        end = items[i + 1][1][2] if i + 1 < len(items) else fsize - base
        nbytes = end - off
        n = 1
        for d in dims: n *= d
        total_params += n
        h = hist.setdefault(ty, {'count': 0, 'bytes': 0, 'params': 0})
        h['count'] += 1; h['bytes'] += nbytes; h['params'] += n
    kvmap = {k: v for k, t, v in kvs if isinstance(v, (int, float, str)) and
             any(s in k for s in ('architecture', 'block_count', 'embedding_length', 'context_length', 'file_type'))}
    emit({'phase': 'p25', 'tag': tag, 'path': path, 'file_bytes': fsize, 'version': ver,
          'n_tensors': len(tensors), 'total_params': total_params,
          'eff_bpw_vs_params': round((fsize * 8) / max(total_params, 1), 3),
          'hist': hist, 'kv': kvmap})
    return set(tensors.keys())

master = census(D + '/glimmer/glimmer-master-f16.gguf', 'glimmer_master_f16')
for path, tag in ((D + '/glimmer/glimmer-baseline-q4km.gguf', 'glimmer_q4km'),
                  (D + '/glimmer/glimmer-shadow-q8.gguf', 'glimmer_shadow_q8'),
                  (NV + '/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-Q3_K_M.gguf', 'glimmer_q3km'),
                  (NV + '/models/work/auth-phase2/qwen4-f16.gguf', 'qwen4_f16'),
                  (NV + '/models/work/auth-phase2/qwen4-q8_0-trunkmix.gguf', 'qwen4_q8_trunkmix')):
    try:
        names = census(path, tag)
        if tag.startswith('glimmer'):
            missing = sorted(master - names); extra = sorted(names - master)
            emit({'phase': 'p25_diff', 'tag': tag, 'missing_vs_master': missing[:40],
                  'n_missing': len(missing), 'extra_vs_master': extra[:40], 'n_extra': len(extra)})
    except Exception as e:
        emit({'phase': 'p25', 'tag': tag, 'error': str(e)[:200]})
# Qwen4 UD-Q4_K_M two shards
qnames = set()
for sh in ('Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf', 'Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf'):
    try:
        qnames |= census(NV + '/models/llm/unsloth/Qwen4-35B-A3B-GGUF/' + sh, 'qwen4_ud_q4km_' + sh[-12:-5])
    except Exception as e:
        emit({'phase': 'p25', 'tag': sh, 'error': str(e)[:200]})
emit({'phase': 'p25', 'tag': 'qwen4_ud_q4km_union', 'n_tensors': len(qnames)})

# ---------------- #29 retrospective shard grade ----------------
shards = []
for i in range(12):
    m = json.load(open(f'{D}/glimmer/shadow/manifest-{i}.json'))
    wsum = 0.0; psum = 0; mx = (None, 0.0); rec = 0; tot = 0
    for nm, e in m.items():
        tot += 1
        if e.get('recipe') and 'rel_l2' in e:
            rec += 1; wsum += e['rel_l2'] * e['params']; psum += e['params']
            if e['rel_l2'] > mx[1]: mx = (nm, e['rel_l2'])
    shards.append({'shard': i, 'n_tensors': tot, 'n_recipe': rec,
                   'wmean_rel_l2': round(wsum / max(psum, 1), 5), 'max_tensor': mx[0], 'max_rel_l2': round(mx[1], 5)})
med = float(np.median([s['wmean_rel_l2'] for s in shards]))
for s in shards:
    s['vs_median'] = round(s['wmean_rel_l2'] / med, 3)
    s['flag_1p5x'] = s['wmean_rel_l2'] > 1.5 * med
    emit({'phase': 'p29', **s})
emit({'phase': 'p29_summary', 'median_shard_wmean': med, 'any_flagged': any(s['flag_1p5x'] for s in shards)})

# spot-verify: decode 3 parts vs master F16
ver, kvs, tensors, base = dl.gguf_read_full(D + '/glimmer/glimmer-master-f16.gguf')
m0 = json.load(open(f'{D}/glimmer/shadow/manifest-0.json'))
picks = [nm for nm, e in list(m0.items())[:200] if e.get('recipe')][:3]
def q8_decode(raw, n):
    nb = n // 32
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 34)
    scales = b[:, :2].copy().view('<f2').reshape(nb).astype(np.float32)
    q = b[:, 2:].copy().view(np.int8).astype(np.float32)
    return (q * scales[:, None]).reshape(-1)
for nm in picks:
    e = m0[nm]
    part = f'{D}/glimmer/shadow/parts/{nm}.q8'
    raw = open(part, 'rb').read()
    n = e['params']
    dec = q8_decode(raw, n)
    W = dl.read_f16_any(D + '/glimmer/glimmer-master-f16.gguf', base, tensors[nm]).reshape(-1)
    rl = float(np.linalg.norm(dec - W) / np.linalg.norm(W))
    emit({'phase': 'p29_verify', 'tensor': nm, 'manifest_rel_l2': round(e['rel_l2'], 5),
          'decoded_rel_l2': round(rl, 5), 'part_bytes': len(raw), 'manifest_len': e['len']})

# ---------------- #12 transfer grade ----------------
sens = json.load(open(D + '/glimmer/sensitivity-map.json'))['ranking']
def tclass(nm):
    for c in ('attn_v', 'attn_k', 'attn_q', 'attn_gate', 'attn_qkv_gate', 'attn_output', 'ffn_down_exps',
              'ffn_gate_exps', 'ffn_up_exps', 'ffn_down_shexp', 'ffn_gate_shexp', 'ffn_up_shexp',
              'ffn_down', 'ffn_gate', 'ffn_up', 'output', 'token_embd'):
        if c in nm: return c
    return 'other'
from collections import defaultdict
gc = defaultdict(list)
for r in sens: gc[tclass(r['name'])].append(r['q8_rel_l2'])
gsum = {c: round(float(np.mean(v)), 5) for c, v in sorted(gc.items(), key=lambda kv: np.mean(kv[1]))}
emit({'phase': 'p12', 'model': 'glimmer', 'class_mean_q8_rel_l2_ascending': gsum, 'n': len(sens)})

# Qwen4: same signal on sampled tensors from its F16 GGUF
qpath = NV + '/models/work/auth-phase2/qwen4-f16.gguf'
ver, kvs, qtensors, qbase = dl.gguf_read_full(qpath)
layers = sorted({int(nm.split('.')[1]) for nm in qtensors if nm.startswith('blk.')})
pick_layers = sorted({0, 1, layers[len(layers) // 2], layers[-1]})
qc = defaultdict(list)
qn = 0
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
    qc[tclass(nm)].append(dl.q8_0_roundtrip_rel_l2(W))
    qn += 1
    if qn % 12 == 0: print(f"[p12 qwen sampled {qn}]", flush=True)
qsum = {c: round(float(np.mean(v)), 5) for c, v in sorted(qc.items(), key=lambda kv: np.mean(kv[1]))}
emit({'phase': 'p12', 'model': 'qwen4', 'sampled_tensors': qn, 'pick_layers': pick_layers,
      'class_mean_q8_rel_l2_ascending': qsum})
# shared-class rank comparison
shared = [c for c in gsum if c in qsum]
gr = {c: i for i, c in enumerate(sorted(shared, key=lambda c: gsum[c]))}
qr = {c: i for i, c in enumerate(sorted(shared, key=lambda c: qsum[c]))}
emit({'phase': 'p12_rank', 'shared_classes': shared,
      'rank_pairs_glimmer_vs_qwen': {c: (gr[c], qr[c]) for c in shared}})
jf.close()
print('T DONE', flush=True)
_stop = True
