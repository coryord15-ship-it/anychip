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
OUT = os.path.join(HOME, "wave4-results-t4"); os.makedirs(OUT, exist_ok=True)
jf = open(OUT + '/results.jsonl', 'w')
def emit(row):
    jf.write(json.dumps(row) + '\n'); jf.flush()
    print('[%s] %s' % (time.strftime('%H:%M:%S'), str(row)[:700]), flush=True)

def sh(cmd, t=180):
    pr = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
    return (pr.stdout + pr.stderr).strip()

D = '/mnt/nvme-stage/our-exl3/doors'
NV = '/mnt/nvme-stage'
emit({'phase': 'find_tq_ref', 'out': sh("find /mnt/nvme-stage/our-exl3 -name 'tq_ref*' -o -name 'tq*.py' | head; ls /mnt/nvme-stage/our-exl3/ | head -30")})
emit({'phase': 'shard_body', 'out': sh(f"sed -n 1,70p {D}/pair/shard0_body.py")})
emit({'phase': 'hotexpert_files', 'out': sh("ls -la /mnt/nvme-stage/tools/hot-expert-run/; python3 -c \"import json; d=json.load(open('/mnt/nvme-stage/tools/hot-expert-run/hot-expert-results.json')); print(type(d)); print(str(d)[:600])\"")})
jf.close()
print('T4 DONE', flush=True)
_stop = True
