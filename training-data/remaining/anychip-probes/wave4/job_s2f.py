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
OUT = os.path.join(HOME, "wave4-results-s2f"); os.makedirs(OUT, exist_ok=True)
jf = open(OUT + '/results.jsonl', 'w')
def emit(row):
    jf.write(json.dumps(row) + '\n'); jf.flush()
    print('[%s] %s' % (time.strftime('%H:%M:%S'), str(row)[:900]), flush=True)
BIN = os.path.expanduser('~/wave4-llama/build/bin')
SRC = '/mnt/nvme-stage/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/Particle-Muse-Glimmer-1.5-30B-Q3_K_M.gguf'
sys.path.insert(0, '/mnt/nvme-stage/our-exl3/doors')
import doors_lib as dl
ver, kvs, tensors, base = dl.gguf_read_full(SRC)
items = sorted(tensors.items(), key=lambda kv: kv[1][2])
fsize = os.path.getsize(SRC)
sizes = {}
for i, (nm, (dims, ty, off)) in enumerate(items):
    end = items[i + 1][1][2] if i + 1 < len(items) else fsize - base
    sizes[nm] = end - off
victim = 'blk.0.ffn_down.weight'
assert victim in tensors, [nm for nm in tensors if 'ffn_down' in nm][:5]
entries = []
for nm, (dims, ty, off) in items:
    tid = dl.TYPE_IDS.get(ty)
    if tid is None and ty.startswith('T') and ty[1:].isdigit(): tid = int(ty[1:])
    entries.append({'name': nm, 'dims': list(dims), 'type_id': tid, 'src': SRC, 'src_off': base + off, 'len': sizes[nm]})
WORK = os.path.join(HOME, 'wave4', 's2'); os.makedirs(WORK, exist_ok=True)
dl.gguf_write_file(WORK + '/v_missing_lm.gguf', ver, kvs, [e for e in entries if e['name'] != victim])
emit({'phase': 'p32_lm_setup', 'victim': victim, 'victim_bytes': sizes[victim], 'n_tensors': len(tensors)})
def run(cmd, t=600):
    t0 = time.time()
    try:
        pr = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t, env=dict(os.environ))
        return pr.returncode, pr.stdout + '\n' + pr.stderr, round(time.time() - t0, 1)
    except subprocess.TimeoutExpired as e:
        o = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or '')
        return -99, o + ' TIMEOUT', round(time.time() - t0, 1)
for tag, path in (('control_q3km_intact_cpu', SRC), ('missing_tensor_lm', WORK + '/v_missing_lm.gguf')):
    rc, out, secs = run(f"ROCR_VISIBLE_DEVICES=0 {BIN}/llama-cli -m {path} -ngl 0 -p 'The capital of France is' -n 4 --no-warmup < /dev/null 2>&1 | tail -25")
    emit({'phase': 'p32', 'variant': tag, 'pipe_rc': rc, 'secs': secs, 'output_tail': out[-700:]})
jf.close()
print('S2F DONE', flush=True)
_stop = True
