import subprocess, threading, time, os, json
_stop = False
def heartbeat():
    t0 = time.time()
    while not _stop:
        time.sleep(30); print(f"[hb {int(time.time()-t0)}s]", flush=True)
threading.Thread(target=heartbeat, daemon=True).start()
HOME = os.path.expanduser("~")
OUT = os.path.join(HOME, "wave4-results-s2e"); os.makedirs(OUT, exist_ok=True)
jf = open(OUT + '/results.jsonl', 'w')
def emit(row):
    jf.write(json.dumps(row) + '\n'); jf.flush()
    print('[%s] %s' % (time.strftime('%H:%M:%S'), str(row)[:900]), flush=True)
BIN = os.path.expanduser('~/wave4-llama/build/bin')
WORK = os.path.join(HOME, 'wave4', 's2')
def run(cmd, t=300):
    t0 = time.time()
    try:
        pr = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t, env=dict(os.environ))
        return pr.returncode, pr.stdout + '\n' + pr.stderr, round(time.time() - t0, 1)
    except subprocess.TimeoutExpired as e:
        o = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or '')
        return -99, o + ' TIMEOUT', round(time.time() - t0, 1)
# control first: the intact mmproj and the 29-byte error-text file
for tag, path in (('control_mmproj_intact', '/mnt/nvme-stage/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf'),
                  ('missing_tensor', WORK + '/v_missing.gguf'),
                  ('bad_dtype', WORK + '/v_baddtype.gguf'),
                  ('truncated', WORK + '/v_trunc.gguf'),
                  ('error_text_file', os.path.expanduser('~/joe-link/gap-probe/qwen1.5-moe-a2.7b-chat-q4_k_m.gguf'))):
    rc, out, secs = run(f"ROCR_VISIBLE_DEVICES=0 {BIN}/llama-cli -m {path} -ngl 0 -p 'The capital of France is' -n 8 --no-warmup < /dev/null 2>&1 | tail -25")
    emit({'phase': 'p32', 'variant': tag, 'pipe_rc': rc, 'secs': secs, 'output_tail': out[-700:]})
jf.close()
print('S2E DONE', flush=True)
_stop = True
