import subprocess, threading, time, os, sys, json, urllib.request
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
OUT = os.path.join(HOME, "wave4-results-s2"); os.makedirs(OUT, exist_ok=True)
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

def vram():
    rc, out, _ = run("/opt/rocm/bin/rocm-smi --showmeminfo vram 2>/dev/null | grep -i 'GPU\\[0\\]' -A0 | head -2; /opt/rocm/bin/rocm-smi --showmeminfo vram 2>/dev/null | grep -i used | head -1", 60, env=dict(os.environ))
    return out.strip()[:200]
emit({'phase': 'vram_baseline', 'vram': vram()})

# ---------------- #47 loss-tail (chunk granularity) ----------------
for tag, model, ngl in (('q4km_base', Q4, 30), ('q3km_ship', Q3, 99)):
    rc, out, secs = run(f"{BIN}/llama-perplexity -m {model} -f {CAL} -c 1024 -ngl {ngl} --chunks 24", 2400)
    ppls = []
    for line in out.splitlines():
        if 'PPL' in line and '=' in line:
            try: ppls.append(float(line.split('=')[1].split('+')[0].strip()))
            except Exception: pass
    if ppls:
        a = np.array(ppls)
        emit({'phase': 'p47', 'model': tag, 'rc': rc, 'secs': secs, 'n_chunks': len(ppls),
              'mean_ppl': round(float(a.mean()), 4), 'median_ppl': round(float(np.median(a)), 4),
              'worst_chunk_ppl': round(float(a.max()), 4), 'worst_decile_mean': round(float(np.sort(a)[-max(1, len(a) // 10):].mean()), 4),
              'chunk_ppls': [round(float(x), 3) for x in ppls]})
    else:
        emit({'phase': 'p47', 'model': tag, 'rc': rc, 'secs': secs, 'error_tail': out[-500:]})

# ---------------- #30 concurrent sessions ----------------
PORT = 18099
def http(path, payload=None, t=600):
    req = urllib.request.Request(f'http://127.0.0.1:{PORT}{path}',
                                 data=json.dumps(payload).encode() if payload else None,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=t) as r:
        return json.loads(r.read().decode())

PROMPT = ("The city of New Amsterdam was founded in 1624 at the southern tip of Manhattan Island. "
          "It served as the seat of the colonial government in New Netherland territory. "
          "The city grew slowly, trading furs and provisions with the Lenape people. ") * 3
for par in (1, 2, 4):
    srv = subprocess.Popen([BIN + '/llama-server', '-m', Q3, '-ngl', '99', '-c', '8192',
                            '--parallel', str(par), '--port', str(PORT), '--host', '127.0.0.1'],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=ENV)
    try:
        ok = False
        for _ in range(120):
            time.sleep(2)
            try:
                http('/health', None, 5); ok = True; break
            except Exception: pass
        emit({'phase': 'p30_server', 'parallel': par, 'up': ok})
        if not ok: continue
        def one(i):
            t0 = time.time()
            r = http('/completion', {'prompt': PROMPT, 'n_predict': 128, 'temperature': 0.0, 'seed': 100 + i})
            wall = time.time() - t0
            tm = r.get('timings', {})
            return {'i': i, 'wall_s': round(wall, 2), 'tg_tps': tm.get('predicted_per_second'),
                    'n_predicted': tm.get('predicted_n')}
        ths = []
        import concurrent.futures as cf
        t0 = time.time()
        with cf.ThreadPoolExecutor(max_workers=par) as ex:
            res = list(ex.map(one, range(par)))
        total_wall = time.time() - t0
        toks = sum(r['n_predicted'] or 0 for r in res)
        emit({'phase': 'p30', 'parallel': par, 'sessions': res, 'total_wall_s': round(total_wall, 2),
              'aggregate_tps': round(toks / total_wall, 2) if total_wall else None})
    finally:
        srv.terminate()
        try: srv.wait(timeout=30)
        except Exception: srv.kill()
        time.sleep(3)
emit({'phase': 'vram_after_p30', 'vram': vram()})

# ---------------- #32 silent-fallback census ----------------
sys.path.insert(0, '/mnt/nvme-stage/our-exl3/doors')
import doors_lib as dl
SRC = os.path.expanduser('~/joe-link/gap-probe/qwen1.5-moe-a2.7b-chat-q4_k_m.gguf')
WORK = os.path.join(HOME, 'wave4', 's2'); os.makedirs(WORK, exist_ok=True)
ver, kvs, tensors, base = dl.gguf_read_full(SRC)
items = sorted(tensors.items(), key=lambda kv: kv[1][2])
fsize = os.path.getsize(SRC)
sizes = {}
for i, (nm, (dims, ty, off)) in enumerate(items):
    end = items[i + 1][1][2] if i + 1 < len(items) else fsize - base
    sizes[nm] = end - off
victim = next(nm for nm in tensors if 'blk.0.ffn_down' in nm)
emit({'phase': 'p32_setup', 'src_tensors': len(tensors), 'victim': victim, 'victim_bytes': sizes[victim]})

def build(entries, out):
    dl.gguf_write_file(out, ver, kvs, entries)
    return out
base_entries = []
for nm, (dims, ty, off) in items:
    base_entries.append({'name': nm, 'dims': list(dims), 'type_id': dl.TYPE_IDS[ty],
                         'src': SRC, 'src_off': base + off, 'len': sizes[nm]})
variants = {}
variants['missing_tensor'] = build([e for e in base_entries if e['name'] != victim], WORK + '/v_missing.gguf')
mod = [dict(e) for e in base_entries]
for e in mod:
    if e['name'] == victim: e['type_id'] = 99
variants['bad_dtype'] = build(mod, WORK + '/v_baddtype.gguf')
trunc = WORK + '/v_trunc.gguf'
with open(SRC, 'rb') as f: data = f.read(int(fsize * 0.6))
open(trunc, 'wb').write(data)
variants['truncated'] = trunc
for tag, path in variants.items():
    rc, out, secs = run(f"ROCR_VISIBLE_DEVICES=0 {BIN}/llama-cli -m {path} -ngl 0 -p 'The capital of France is' -n 8 --no-warmup -no-cnv 2>&1 | tail -30", 300, env=dict(os.environ))
    emit({'phase': 'p32', 'variant': tag, 'rc': rc, 'secs': secs, 'output_tail': out[-600:]})
jf.close()
print('S2 DONE', flush=True)
_stop = True
