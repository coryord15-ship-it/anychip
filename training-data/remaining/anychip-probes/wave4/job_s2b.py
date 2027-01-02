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
OUT = os.path.join(HOME, "wave4-results-s2b"); os.makedirs(OUT, exist_ok=True)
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

# what is the gap-probe file, really?
emit({'phase': 'gap_probe_id', 'out': sh("ls -la ~/joe-link/gap-probe/; head -c 200 ~/joe-link/gap-probe/qwen1.5-moe-a2.7b-chat-q4_k_m.gguf | od -c | head -8")})
emit({'phase': 'small_ggufs', 'out': sh("for f in /mnt/nvme-stage/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/*.gguf; do echo \"$f $(stat -c%s \\\"$f\\\") $(head -c4 \\\"$f\\\")\"; done")})

# ---------------- #47 rerun: build a long enough eval file ----------------
txt = open(CAL, encoding='utf-8', errors='replace').read()
evalfile = os.path.expanduser('~/wave4/s2b-eval.txt')
open(evalfile, 'w', encoding='utf-8').write('\n\n'.join([txt] * 5))
emit({'phase': 'p47_evalfile', 'chars': len(txt) * 5})
for tag, model, ngl in (('q4km_base', Q4, 30), ('q3km_ship', Q3, 99)):
    rc, out, secs = run(f"{BIN}/llama-perplexity -m {model} -f {evalfile} -c 512 -ngl {ngl} --chunks 12", 2400)
    ppls = []
    for line in out.splitlines():
        if 'PPL' in line and '=' in line:
            try: ppls.append(float(line.split('=')[1].split('+')[0].strip()))
            except Exception: pass
    if ppls:
        a = np.array(ppls)
        emit({'phase': 'p47', 'model': tag, 'rc': rc, 'secs': secs, 'n_chunks': len(ppls),
              'mean_ppl': round(float(a.mean()), 4), 'median_ppl': round(float(np.median(a)), 4),
              'worst_chunk_ppl': round(float(a.max()), 4),
              'worst_decile_mean': round(float(np.sort(a)[-max(1, len(a) // 10):].mean()), 4),
              'chunk_ppls': [round(float(x), 3) for x in ppls]})
    else:
        emit({'phase': 'p47', 'model': tag, 'rc': rc, 'secs': secs, 'error_tail': out[-500:]})

# ---------------- #32 with a verified small GGUF ----------------
sys.path.insert(0, '/mnt/nvme-stage/our-exl3/doors')
import doors_lib as dl
cands = []
gdir = '/mnt/nvme-stage/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF'
for fn in os.listdir(gdir):
    p = os.path.join(gdir, fn)
    with open(p, 'rb') as f:
        if f.read(4) == b'GGUF': cands.append((os.path.getsize(p), p))
cands.sort()
SRC = cands[0][1]
emit({'phase': 'p32_src', 'src': SRC, 'bytes': cands[0][0]})
WORK = os.path.join(HOME, 'wave4', 's2'); os.makedirs(WORK, exist_ok=True)
ver, kvs, tensors, base = dl.gguf_read_full(SRC)
items = sorted(tensors.items(), key=lambda kv: kv[1][2])
fsize = os.path.getsize(SRC)
sizes = {}
for i, (nm, (dims, ty, off)) in enumerate(items):
    end = items[i + 1][1][2] if i + 1 < len(items) else fsize - base
    sizes[nm] = end - off
victim = next((nm for nm in tensors if 'ffn_down' in nm and nm.startswith('blk.0.')), None) or \
         next(nm for nm in tensors if nm.startswith('blk.0.') and 'weight' in nm)
emit({'phase': 'p32_setup', 'src_tensors': len(tensors), 'victim': victim, 'victim_bytes': sizes[victim]})
base_entries = []
for nm, (dims, ty, off) in items:
    base_entries.append({'name': nm, 'dims': list(dims), 'type_id': dl.TYPE_IDS[ty],
                         'src': SRC, 'src_off': base + off, 'len': sizes[nm]})
variants = {}
variants['missing_tensor'] = dl.gguf_write_file(WORK + '/v_missing.gguf', ver, kvs,
                                                [e for e in base_entries if e['name'] != victim]) and WORK + '/v_missing.gguf'
mod = [dict(e) for e in base_entries]
for e in mod:
    if e['name'] == victim: e['type_id'] = 99
dl.gguf_write_file(WORK + '/v_baddtype.gguf', ver, kvs, mod)
variants['bad_dtype'] = WORK + '/v_baddtype.gguf'
with open(SRC, 'rb') as f: data = f.read(int(fsize * 0.6))
open(WORK + '/v_trunc.gguf', 'wb').write(data)
variants['truncated'] = WORK + '/v_trunc.gguf'
for tag, path in variants.items():
    rc, out, secs = run(f"ROCR_VISIBLE_DEVICES=0 {BIN}/llama-cli -m {path} -ngl 0 -p 'The capital of France is' -n 8 --no-warmup -no-cnv 2>&1 | tail -30", 300, env=dict(os.environ))
    emit({'phase': 'p32', 'variant': tag, 'rc': rc, 'secs': secs, 'output_tail': out[-600:]})
jf.close()
print('S2B DONE', flush=True)
_stop = True
