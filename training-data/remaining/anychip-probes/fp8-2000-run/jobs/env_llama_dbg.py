#!/usr/bin/env python3
import os, subprocess, time
BIN = os.path.expanduser('~/wave4-llama/build/bin/llama-server')
MODEL = '/mnt/nvme-stage/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/Particle-Muse-Glimmer-1.5-30B-Q3_K_M.gguf'
log = open('/tmp/llama_dbg.log', 'w')
for args, tag in ((['-m', MODEL, '-c', '512', '--port', '18098', '--host', '127.0.0.1'], 'cpu_only'),
                  (['-m', MODEL, '-ngl', '99', '-c', '512', '--port', '18098', '--host', '127.0.0.1'], 'ngl99')):
    log.write(f'\n===== {tag} =====\n'); log.flush()
    p = subprocess.Popen([BIN] + args, stdout=log, stderr=subprocess.STDOUT)
    t0 = time.time(); up = False
    while time.time() - t0 < 90:
        if p.poll() is not None: break
        try:
            import urllib.request
            with urllib.request.urlopen('http://127.0.0.1:18098/health', timeout=2) as r:
                if r.status == 200: up = True; break
        except Exception: pass
        time.sleep(2)
    print(f'{tag}: up={up} rc={p.poll()} after {time.time() - t0:.0f}s', flush=True)
    if p.poll() is None:
        p.terminate()
        try: p.wait(timeout=15)
        except Exception: p.kill()
    time.sleep(3)
print(open('/tmp/llama_dbg.log').read()[-2500:], flush=True)
