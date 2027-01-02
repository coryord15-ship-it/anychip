import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""WHY W30: which visible device kills the wave4-llama ggml-hip load?
llama-cli mask sweep on the Glimmer GGUF (the session-7 crasher),
-ngl 99, tiny generation, rc + stderr tail per mask."""
import subprocess, time, json
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
BIN = os.path.expanduser('~/wave4-llama/build/bin')
CLI = f'{BIN}/llama-cli'
GLIM = os.path.expanduser('~/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/Particle-Muse-Glimmer-1.5-30B-Q3_K_M.gguf')
if not os.path.exists(GLIM):
    GLIM = '/mnt/nvme-stage/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/Particle-Muse-Glimmer-1.5-30B-Q3_K_M.gguf'
OUT = os.path.expanduser('~/fp8-2000-run-out')
BASE = dict(os.environ); BASE['TENSILE_AUTO_GSU_ALGO'] = '1'

def run_arm(name, env_extra, ngl=99, tmo=420):
    env = dict(BASE); env.update(env_extra)
    cmd = [CLI, '-m', GLIM, '-ngl', str(ngl), '-p', 'The pier was rebuilt in', '-n', '1', '--no-display-prompt']
    s = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=tmo)
        tail = (r.stderr + r.stdout).strip().replace('\n', ' | ')[-350:]
        out = {'rc': r.returncode, 'wall_s': round(time.time() - s, 1), 'tail': tail}
    except subprocess.TimeoutExpired:
        out = {'rc': 'TIMEOUT', 'wall_s': tmo, 'tail': ''}
    hb(f'{name}: rc={out["rc"]} wall={out["wall_s"]} tail=...{out["tail"][-160:]}')
    return out

res = {}
res['cpu_control_ngl0'] = run_arm('cpu_control_ngl0', {}, ngl=0)
res['all_visible'] = run_arm('all_visible', {})
res['hip0'] = run_arm('hip0', {'HIP_VISIBLE_DEVICES': '0', 'ROCR_VISIBLE_DEVICES': '0'})
res['hip1_5700'] = run_arm('hip1_5700', {'HIP_VISIBLE_DEVICES': '1', 'ROCR_VISIBLE_DEVICES': '1'})
res['hip2_igpu'] = run_arm('hip2_igpu', {'HIP_VISIBLE_DEVICES': '2', 'ROCR_VISIBLE_DEVICES': '2'})
res['hip01'] = run_arm('hip01', {'HIP_VISIBLE_DEVICES': '0,1', 'ROCR_VISIBLE_DEVICES': '0,1'})
res['hip02'] = run_arm('hip02', {'HIP_VISIBLE_DEVICES': '0,2', 'ROCR_VISIBLE_DEVICES': '0,2'})
res['hip12'] = run_arm('hip12', {'HIP_VISIBLE_DEVICES': '1,2', 'ROCR_VISIBLE_DEVICES': '1,2'})
with open(f'{OUT}/why2_w30.json', 'w') as fh: json.dump(res, fh, indent=1)
hb('WROTE why2_w30.json')
print('DONE')
