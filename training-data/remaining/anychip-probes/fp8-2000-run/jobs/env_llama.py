#!/usr/bin/env python3
"""FP8-2000 session 7, env_llama: serving vehicle for #663/#694/#695.
llama-server + Glimmer Q3_K_M GGUF (fits the 16 GB card). Idle-gap
first-token timings + a reload arm. Checkpointed to
~/fp8-2000-run-out/env_llama.json."""
import json, os, subprocess, time, urllib.request
t0 = time.time()
OUTD = os.path.expanduser('~/fp8-2000-run-out'); os.makedirs(OUTD, exist_ok=True)
OUT = f'{OUTD}/env_llama.json'
R = {}
if os.path.exists(OUT):
    try: R = json.load(open(OUT))
    except Exception: R = {}
def prog(m):
    print(f'[{time.time()-t0:7.1f}s] {m}', flush=True)
    try: json.dump(R, open(OUT, 'w'), indent=1)
    except Exception: pass
BIN = os.path.expanduser('~/wave4-llama/build/bin/llama-server')
MODEL = '/mnt/nvme-stage/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/Particle-Muse-Glimmer-1.5-30B-Q3_K_M.gguf'
PORT = 18099
BASE = f'http://127.0.0.1:{PORT}'

def start_server():
    w0 = time.time()
    env = dict(os.environ)
    env['HIP_VISIBLE_DEVICES'] = '0'; env['ROCR_VISIBLE_DEVICES'] = '0'  # multi-device enumeration segfaults this build (dbg 2027-01-01)
    p = subprocess.Popen([BIN, '-m', MODEL, '-ngl', '99', '-c', '2048', '--port', str(PORT), '--host', '127.0.0.1'],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    while time.time() - w0 < 420:
        try:
            with urllib.request.urlopen(BASE + '/health', timeout=3) as r:
                if r.status == 200:
                    return p, time.time() - w0
        except Exception:
            pass
        if p.poll() is not None:
            return p, -1
        if int(time.time() - w0) % 15 == 0: prog(f'waiting for server ({time.time() - w0:.0f}s)')
        time.sleep(2)
    return p, -2

def completion(prompt='The capital of France is', n=8):
    body = json.dumps({'prompt': prompt, 'n_predict': n, 'temperature': 0.0, 'stream': True}).encode()
    req = urllib.request.Request(BASE + '/completion', data=body, headers={'Content-Type': 'application/json'})
    w0 = time.time(); ttft = None; ntok = 0; first_text = ''
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode('utf-8', 'replace').strip()
            if line.startswith('data:'):
                try: j = json.loads(line[5:])
                except Exception: continue
                if j.get('content'):
                    if ttft is None:
                        ttft = time.time() - w0; first_text = j['content']
                    ntok += 1
                if j.get('stop'): break
    return {'ttft_s': round(ttft, 3) if ttft is not None else None,
            'total_s': round(time.time() - w0, 3), 'chunks': ntok, 'first_text': first_text[:40]}

def sleep_hb(s, tag):
    end = time.time() + s
    while time.time() < end:
        prog(f'{tag} idle ({max(0, end - time.time()):.0f}s left)')
        time.sleep(min(10, max(0.1, end - time.time())))

srv = None
try:
    if not R.get('load1_s') or R.get('load1_s', 0) < 0:
        srv, load_s = start_server()
        R['load1_s'] = round(load_s, 1)
        prog(f'server up, load1={load_s:.1f}s rc={srv.poll()}')
        if load_s < 0: raise RuntimeError('server failed to start')
        R['req_busy1'] = completion(); prog(f"req_busy1: {R['req_busy1']}")
        R['req_busy2'] = completion(); prog(f"req_busy2: {R['req_busy2']}")
        sleep_hb(30, 'gap30')
        R['req_gap30'] = completion(); prog(f"req_gap30: {R['req_gap30']}")
        sleep_hb(120, 'gap120')
        R['req_gap120'] = completion(); prog(f"req_gap120: {R['req_gap120']}")
        srv.terminate()
        try: srv.wait(timeout=30)
        except Exception: srv.kill()
        srv = None
        prog('server 1 stopped (checkpointed)')
    if not R.get('load2_s') or R.get('load2_s', 0) < 0:
        srv, load_s = start_server()
        R['load2_s'] = round(load_s, 1)
        prog(f'server restarted on warm GPU, load2={load_s:.1f}s')
        if load_s < 0: raise RuntimeError('server restart failed')
        R['req_after_reload'] = completion(); prog(f"req_after_reload: {R['req_after_reload']}")
        R['req_after_reload2'] = completion(); prog(f"req_after_reload2: {R['req_after_reload2']}")
finally:
    if srv is not None:
        try: srv.terminate()
        except Exception: pass
prog('env_llama COMPLETE')
