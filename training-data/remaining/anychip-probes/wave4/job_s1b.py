import subprocess, threading, time, os, sys, json

_stop = False
def heartbeat():
    t0 = time.time()
    while not _stop:
        time.sleep(30); print(f"[hb {int(time.time()-t0)}s]", flush=True)
threading.Thread(target=heartbeat, daemon=True).start()

HOME = os.path.expanduser("~")
OUT = os.path.join(HOME, "wave4-results-s1b"); os.makedirs(OUT, exist_ok=True)
jf = open(OUT + '/results.jsonl', 'w')
def emit(row):
    jf.write(json.dumps(row) + '\n'); jf.flush()
    print('[%s] %s' % (time.strftime('%H:%M:%S'), str(row)[:800]), flush=True)

BIN = os.path.expanduser('~/wave4-llama/build/bin')
MODEL = '/mnt/nvme-stage/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/Particle-Muse-Glimmer-1.5-30B-Q3_K_M.gguf'
emit({'phase': 'env', 'bin_ls': os.listdir(BIN) if os.path.isdir(BIN) else 'MISSING',
      'model_exists': os.path.exists(MODEL)})

def run(cmd, t=900):
    t0 = time.time()
    try:
        pr = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
        return pr.returncode, (pr.stdout + '\n' + pr.stderr), round(time.time() - t0, 1)
    except subprocess.TimeoutExpired as e:
        return -99, ((e.stdout or b'').decode() if isinstance(e.stdout, bytes) else (e.stdout or '')) + ' TIMEOUT', round(time.time() - t0, 1)

def vram():
    rc, out, _ = run("/opt/rocm/bin/rocm-smi --showmeminfo vram 2>/dev/null | grep -i 'used' | head -4", 60)
    return out.strip()[:300]
run("pkill -f llama-bench; sleep 2", 30)
emit({'phase': 'vram_baseline', 'vram': vram()})

# KV analytic from GGUF metadata (venv python + gguf-py from the built tree)
KV_PY = r"""
import sys, json
sys.path.insert(0, "/mnt/nvme-stage/our-exl3/doors")
import doors_lib as dl
ver, kvs, tensors, base = dl.gguf_read_full("/mnt/nvme-stage/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/Particle-Muse-Glimmer-1.5-30B-Q3_K_M.gguf")
out = {k: v for k, t, v in kvs if isinstance(v, (int, float)) and any(w in k for w in ("block_count", "embedding_length", "head_count", "key_length", "value_length", "context_length", "attention"))}
print("KVJSON " + json.dumps(out), flush=True)
"""
open('/tmp/w4_kv.py', 'w').write(KV_PY)
rc, out, _ = run(os.path.expanduser('~/torch211-venv/bin/python') + ' /tmp/w4_kv.py', 300)
for line in out.splitlines():
    if line.startswith('KVJSON '): emit({'phase': 'kv_meta', **json.loads(line[7:])})
emit({'phase': 'kv_meta_rc', 'rc': rc, 'tail': out[-300:]})

BENCH = BIN + '/llama-bench'
def bench(tag, args, t=1200):
    rc, out, secs = run(f"ROCR_VISIBLE_DEVICES=0 TENSILE_AUTO_GSU_ALGO=1 {BENCH} -m {MODEL} -ngl 99 {args}", t)
    rows = [l for l in out.splitlines() if '|' in l and ('pp' in l or 'tg' in l)]
    emit({'phase': tag, 'rc': rc, 'secs': secs, 'rows': rows, 'tail': out[-400:] if rc != 0 else ''})

# #24 attention path first (smaller prompts)
bench('p24_fa1_p4096', '-p 4096 -n 128 -fa 1 -ctk f16 -ctv f16')
bench('p24_fa0_p4096', '-p 4096 -n 128 -fa 0 -ctk f16 -ctv f16')
bench('p24_fa1_p16384', '-p 16384 -n 128 -fa 1 -ctk f16 -ctv f16')
bench('p24_fa0_p16384', '-p 16384 -n 128 -fa 0 -ctk f16 -ctv f16')
# #21 KV ablation
for ct in ('f16', 'q8_0', 'q4_0'):
    bench(f'p21_{ct}_p16384', f'-p 16384 -n 128 -fa 1 -ctk {ct} -ctv {ct}')
for ct in ('f16', 'q8_0'):
    bench(f'p21_{ct}_p32768', f'-p 32768 -n 128 -fa 1 -ctk {ct} -ctv {ct}')
emit({'phase': 'vram_after', 'vram': vram()})
jf.close()
print('S1 DONE', flush=True)
_stop = True
