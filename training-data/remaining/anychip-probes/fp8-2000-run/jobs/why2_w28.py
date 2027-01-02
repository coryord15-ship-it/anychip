import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""WHY W28: what re-arms a ~240 ms first-call spike in a warm process?
ABA sequences in child processes: control / OOM+fraction-reset /
empty_cache only / OOM only / shape-novelty. Per-call event timing."""
import subprocess, time, json
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
OUT = os.path.expanduser('~/fp8-2000-run-out')

CHILD = r'''
import sys, time, json
import torch
assert '9070' in torch.cuda.get_device_name(0)
arm = sys.argv[1]
def mm(m, n, k):
    a = torch.randn(m, k, device='cuda', dtype=torch.bfloat16)
    b = torch.randn(k, n, device='cuda', dtype=torch.bfloat16)
    return torch.mm(a, b)
def warm(shapes, reps=4):
    for (m, n, k) in shapes:
        for _ in range(reps): mm(m, n, k)
    torch.cuda.synchronize()
def aba():
    out = []
    seq = ['A', 'B', 'A', 'B', 'A', 'A', 'B', 'A']
    shapes = {'A': (2048, 2048, 4096), 'B': (2048, 2048, 1024)}
    for s in seq:
        m, n, k = shapes[s]
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); mm(m, n, k); e1.record(); torch.cuda.synchronize()
        out.append((s, round(e0.elapsed_time(e1), 3)))
    return out
def induce_oom():
    blocks = []
    try:
        while True:
            blocks.append(torch.empty(512 * 1024 * 1024, dtype=torch.uint8, device='cuda'))
    except RuntimeError:
        pass
    del blocks
    return True
warm([(2048, 2048, 4096), (1024, 1024, 1024), (4096, 1024, 512), (2048, 2048, 1024)])
if arm == 'oom_reset':
    induce_oom()
    torch.cuda.set_per_process_memory_fraction(0.9)
    torch.cuda.empty_cache()
elif arm == 'oom_only':
    induce_oom()
    torch.cuda.empty_cache()
elif arm == 'cache_only':
    torch.cuda.empty_cache()
elif arm == 'novel':
    pass  # B shape already warmed above in all arms; novelty arm instead warms WITHOUT B:
print('ABA ' + json.dumps(aba()))
'''
# novelty arm needs B excluded from warmup: patch per-arm via env flag
CHILD_NOVEL = CHILD.replace("warm([(2048, 2048, 4096), (1024, 1024, 1024), (4096, 1024, 512), (2048, 2048, 1024)])",
                            "warm([(2048, 2048, 4096), (1024, 1024, 1024), (4096, 1024, 512)])")
W = os.path.expanduser('~/why-phase/w28'); os.makedirs(W, exist_ok=True)
open(f'{W}/child.py', 'w').write(CHILD)
open(f'{W}/child_novel.py', 'w').write(CHILD_NOVEL)
res = {}
for arm, script, envx in (('control', 'child.py', {}), ('oom_reset', 'child.py', {}),
                          ('oom_only', 'child.py', {}), ('cache_only', 'child.py', {}),
                          ('novel', 'child_novel.py', {}),
                          ('oom_reset_log', 'child.py', {'HIPBLASLT_LOG_MASK': '31'})):
    a = 'oom_reset' if arm == 'oom_reset_log' else arm
    env = dict(os.environ); env.update(envx)
    r = subprocess.run([sys.executable, f'{W}/{script}', a], capture_output=True, text=True, env=env, timeout=900)
    aba = None
    for line in r.stdout.splitlines():
        if line.startswith('ABA '): aba = json.loads(line[4:])
    res[arm] = {'aba': aba, 'stderr_tail': r.stderr.strip()[-400:] if arm == 'oom_reset_log' else r.stderr.strip()[-150:]}
    hb(f'{arm}: {aba}')
with open(f'{OUT}/why2_w28.json', 'w') as fh: json.dump(res, fh, indent=1)
hb('WROTE why2_w28.json')
print('DONE')
