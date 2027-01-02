import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""Zero-blocked #1670 (SERVE): slow-client end-to-end latency by KV
precision on the real model (Glimmer Q3_K_M, llama-server). Streaming
/completion read with per-event client delays 0 / 100 / 300 ms; the
server-side decode rate is ~8.5 tok/s (118 ms/token), so the 300 ms
arm makes the client the bottleneck by construction."""
import subprocess, time, json, urllib.request, http.client
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
BIN = os.path.expanduser('~/wave4-llama/build/bin')
SRV = f'{BIN}/llama-server'
GLIM = os.path.expanduser('~/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/Particle-Muse-Glimmer-1.5-30B-Q3_K_M.gguf')
if not os.path.exists(GLIM):
    GLIM = '/mnt/nvme-stage/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/Particle-Muse-Glimmer-1.5-30B-Q3_K_M.gguf'
ENV = dict(os.environ); ENV['HIP_VISIBLE_DEVICES'] = '0'; ENV['ROCR_VISIBLE_DEVICES'] = '0'; ENV['TENSILE_AUTO_GSU_ALGO'] = '1'
PORT = 18099
OUT = os.path.expanduser('~/fp8-2000-run-out')
PROMPT = ("The harbour town of Millbrook kept its records in a blue ledger. "
          "In the spring of 1911 the council voted to rebuild the pier, and the clerk "
          "recorded every plank, nail, and wage in a careful hand. ") * 6

def start_server(ctk):
    cmd = [SRV, '-m', GLIM, '-ngl', '30', '--port', str(PORT), '-np', '1',
           '--cache-type-k', ctk, '--cache-type-v', ctk, '-c', '8192']
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=ENV, bufsize=1)
    s = time.time()
    while time.time() - s < 600:
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=5) as r:
                if r.status == 200: return p, time.time() - s
        except Exception: pass
        if p.poll() is not None: return p, -1
        time.sleep(3)
    return p, -2
def stop_server(p):
    try: p.terminate(); p.wait(timeout=30)
    except Exception:
        try: p.kill()
        except Exception: pass
    time.sleep(3)

def slow_completion(delay_s, n=96):
    body = json.dumps({'prompt': PROMPT, 'n_predict': n, 'temperature': 0.0, 'top_k': 1, 'stream': True}).encode()
    conn = http.client.HTTPConnection('127.0.0.1', PORT, timeout=1200)
    s = time.time()
    conn.request('POST', '/completion', body, {'Content-Type': 'application/json'})
    resp = conn.getresponse()
    ntok = 0; timings = None; first_byte = None
    buf = b''
    while True:
        chunk = resp.read1(4096) if hasattr(resp, 'read1') else resp.read(4096)
        if not chunk: break
        if first_byte is None: first_byte = time.time() - s
        buf += chunk
        while b'\n\n' in buf:
            ev, buf = buf.split(b'\n\n', 1)
            if ev.startswith(b'data: '):
                try:
                    d = json.loads(ev[6:])
                    if d.get('content'): ntok += 1
                    if d.get('timings'): timings = d['timings']
                except Exception: pass
        if delay_s: time.sleep(delay_s)
    wall = time.time() - s
    conn.close()
    return {'wall_s': round(wall, 2), 'ttfb_s': round(first_byte, 2) if first_byte else None,
            'events': ntok, 'srv_dec_tps': round(timings['predicted_per_second'], 2) if timings else None,
            'srv_prompt_ms': round(timings['prompt_ms'], 1) if timings else None}

res = {}
for ctk in ('f16', 'q8_0'):
    p, lt = start_server(ctk)
    hb(f'server {ctk} up in {lt:.0f}s')
    if lt <= 0:
        res[ctk] = {'error': f'server failed to start ({lt})'}
        stop_server(p); continue
    warm = slow_completion(0, 32)
    hb(f'{ctk} warmup wall {warm["wall_s"]}s')
    res[ctk] = {}
    for dly in (0.0, 0.1, 0.3):
        r = slow_completion(dly)
        res[ctk][f'delay{int(dly*1000)}ms'] = r
        hb(f'{ctk} delay {dly}: {r}')
    stop_server(p)
with open(f'{OUT}/why2_serve_b.json', 'w') as fh: json.dump(res, fh, indent=1)
hb('WROTE why2_serve_b.json')
print('DONE')
