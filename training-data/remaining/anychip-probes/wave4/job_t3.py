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

def sh(cmd, t=120):
    pr = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
    return (pr.stdout + pr.stderr).strip()

D = '/mnt/nvme-stage/our-exl3/doors'
print(sh(f"grep -rn 'encode_matrix' {D} --include='*.py' | grep -v doors_lib | head -10"), flush=True)
print(sh(f"ls {D}/*.py"), flush=True)
src = open(D + '/doors_lib.py').read().splitlines()
print('\n'.join(src[179:262]), flush=True)
for f in ('ckpt_shared_had.npy', 'ckpt_shared_raw.npy', 'codebook_trellis_pt_had_blk0.npy', 'ckpt_pt_had_blk0.npy'):
    try:
        a = np.load('/mnt/nvme-stage/our-exl3/codebook/' + f)
        print(f, a.shape, a.dtype, 'min/max', float(a.min()), float(a.max()), flush=True)
    except Exception as e:
        print(f, 'ERR', e, flush=True)
print(sh("python3 -c \"import json; d=json.load(open('/mnt/nvme-stage/tools/hot-expert-run/agg-results.json')); print(type(d)); print(json.dumps(d, indent=1)[:1500])\" 2>/dev/null || ls /mnt/nvme-stage/tools/hot-expert-run/"), flush=True)
print("T3 DONE", flush=True)
_stop = True
