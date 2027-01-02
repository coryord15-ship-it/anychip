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
OUT = os.path.join(HOME, "wave4-results-s2c"); os.makedirs(OUT, exist_ok=True)
jf = open(OUT + '/results.jsonl', 'w')
def emit(row):
    jf.write(json.dumps(row) + '\n'); jf.flush()
    print('[%s] %s' % (time.strftime('%H:%M:%S'), str(row)[:800]), flush=True)

BIN = os.path.expanduser('~/wave4-llama/build/bin')
Q3 = '/mnt/nvme-stage/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/Particle-Muse-Glimmer-1.5-30B-Q3_K_M.gguf'
Q4 = '/mnt/nvme-stage/our-exl3/doors/glimmer/glimmer-baseline-q4km.gguf'
CAL = '/mnt/nvme-stage/our-exl3/doors/glimmer/calib-text.txt'
ENV = dict(os.environ, ROCR_VISIBLE_DEVICES='0', TENSILE_AUTO_GSU_ALGO='1')

def run(cmd, t=900, env=None):
    t0 = time.time()
    try:
        pr = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t, env=env or ENV)
        return pr.returncode, pr.stdout + '\n' + pr.stderr, round(time.time() - t0, 1)
    except subprocess.TimeoutExpired as e:
        o = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or '')
        return -99, o + ' TIMEOUT', round(time.time() - t0, 1)

def sh(cmd, t=120):
    pr = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
    return (pr.stdout + pr.stderr).strip()
emit({'phase': 'gap_probe_id', 'out': sh("ls -la ~/joe-link/gap-probe/*.gguf 2>/dev/null; od -A d -t x1 ~/joe-link/gap-probe/qwen1.5-moe-a2.7b-chat-q4_k_m.gguf 2>/dev/null | head -3")})

# ---------------- #47: per-segment perplexity distribution ----------------
txt = open(CAL, encoding='utf-8', errors='replace').read()
big = '\n\n'.join([txt] * 5)
SEG = 2600
segs = [big[i:i + SEG] for i in range(0, SEG * 8, SEG)]
segfiles = []
for i, s in enumerate(segs):
    p = os.path.expanduser(f'~/wave4/seg{i}.txt')
    open(p, 'w', encoding='utf-8').write(s)
    segfiles.append(p)
for tag, model, ngl in (('q4km_base', Q4, 30), ('q3km_ship', Q3, 99)):
    ppls = []
    for p in segfiles:
        rc, out, secs = run(f"{BIN}/llama-perplexity -m {model} -f {p} -c 256 -ngl {ngl} --chunks 1", 1200)
        val = None
        for line in out.splitlines():
            if 'PPL' in line and '=' in line:
                try: val = float(line.split('=')[1].split('+')[0].strip())
                except Exception: pass
        ppls.append(val)
        emit({'phase': 'p47_seg', 'model': tag, 'seg': segfiles.index(p), 'ppl': val, 'rc': rc})
    good = np.array([x for x in ppls if x is not None])
    if len(good):
        emit({'phase': 'p47_dist', 'model': tag, 'n_segments': len(good),
              'mean_ppl': round(float(good.mean()), 4), 'median_ppl': round(float(np.median(good)), 4),
              'worst_seg_ppl': round(float(good.max()), 4), 'best_seg_ppl': round(float(good.min()), 4),
              'worst2_mean': round(float(np.sort(good)[-2:].mean()), 4),
              'seg_ppls': [round(float(x), 3) for x in good]})

# ---------------- #32: mmproj, victim = largest tensor ----------------
sys.path.insert(0, '/mnt/nvme-stage/our-exl3/doors')
import doors_lib as dl
SRC = '/mnt/nvme-stage/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf'
WORK = os.path.join(HOME, 'wave4', 's2'); os.makedirs(WORK, exist_ok=True)
ver, kvs, tensors, base = dl.gguf_read_full(SRC)
items = sorted(tensors.items(), key=lambda kv: kv[1][2])
fsize = os.path.getsize(SRC)
sizes = {}
for i, (nm, (dims, ty, off)) in enumerate(items):
    end = items[i + 1][1][2] if i + 1 < len(items) else fsize - base
    sizes[nm] = end - off
victim = max(sizes, key=sizes.get)
emit({'phase': 'p32_setup', 'src_tensors': len(tensors), 'victim': victim, 'victim_bytes': sizes[victim],
      'names_sample': [nm for nm, _ in items[:6]]})
base_entries = []
for nm, (dims, ty, off) in items:
    base_entries.append({'name': nm, 'dims': list(dims), 'type_id': dl.TYPE_IDS[ty],
                         'src': SRC, 'src_off': base + off, 'len': sizes[nm]})
dl.gguf_write_file(WORK + '/v_missing.gguf', ver, kvs, [e for e in base_entries if e['name'] != victim])
mod = [dict(e) for e in base_entries]
for e in mod:
    if e['name'] == victim: e['type_id'] = 99
dl.gguf_write_file(WORK + '/v_baddtype.gguf', ver, kvs, mod)
with open(SRC, 'rb') as f: data = f.read(int(fsize * 0.6))
open(WORK + '/v_trunc.gguf', 'wb').write(data)
for tag, path in (('missing_tensor', WORK + '/v_missing.gguf'), ('bad_dtype', WORK + '/v_baddtype.gguf'),
                  ('truncated', WORK + '/v_trunc.gguf')):
    rc, out, secs = run(f"ROCR_VISIBLE_DEVICES=0 {BIN}/llama-cli -m {path} -ngl 0 -p 'The capital of France is' -n 8 --no-warmup -no-cnv 2>&1 | tail -30", 300, env=dict(os.environ))
    emit({'phase': 'p32', 'variant': tag, 'rc': rc, 'secs': secs, 'output_tail': out[-600:]})
jf.close()
print('S2C DONE', flush=True)
_stop = True
