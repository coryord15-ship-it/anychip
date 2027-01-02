import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""WHY W30 rerun: remaining masks with per-arm checkpointing and
process-group hard kills (the first run wedged inside the 5700-only
arm past its subprocess timeout). Seeds the three arms the first run
completed, from its output.txt record."""
import subprocess, time, json, signal
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
BIN = os.path.expanduser('~/wave4-llama/build/bin')
CLI = f'{BIN}/llama-cli'
GLIM = os.path.expanduser('~/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/Particle-Muse-Glimmer-1.5-30B-Q3_K_M.gguf')
if not os.path.exists(GLIM):
    GLIM = '/mnt/nvme-stage/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/Particle-Muse-Glimmer-1.5-30B-Q3_K_M.gguf'
OUTP = os.path.expanduser('~/fp8-2000-run-out/why2_w30.json')
BASE = dict(os.environ); BASE['TENSILE_AUTO_GSU_ALGO'] = '1'
res = {
    'cpu_control_ngl0': {'rc': 0, 'wall_s': 52.9, 'tail': '(first run) CPU load + prompt OK'},
    'all_visible': {'rc': -11, 'wall_s': 5.3, 'tail': '(first run) graph_reserve: failed to allocate compute buffers -> Loading model... -> SIGSEGV'},
    'hip0': {'rc': 0, 'wall_s': 2.5, 'tail': '(first run) GPU load OK, prompt 290.5 t/s'},
}
def save():
    with open(OUTP, 'w') as fh: json.dump(res, fh, indent=1)
save()

def run_arm(name, env_extra, tmo=240):
    env = dict(BASE); env.update(env_extra)
    cmd = [CLI, '-m', GLIM, '-ngl', '99', '-p', 'The pier was rebuilt in', '-n', '1', '--no-display-prompt']
    s = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                         start_new_session=True)
    try:
        out, _ = p.communicate(timeout=tmo)
        tail = out.strip().replace('\n', ' | ')[-350:]
        r = {'rc': p.returncode, 'wall_s': round(time.time() - s, 1), 'tail': tail}
    except subprocess.TimeoutExpired:
        try: os.killpg(p.pid, signal.SIGKILL)
        except Exception: pass
        try: out, _ = p.communicate(timeout=30)
        except Exception: out = ''
        r = {'rc': 'TIMEOUT-KILLED', 'wall_s': round(time.time() - s, 1), 'tail': out.strip().replace('\n', ' | ')[-350:]}
    res[name] = r; save()
    hb(f'{name}: rc={r["rc"]} wall={r["wall_s"]} tail=...{r["tail"][-150:]}')
    time.sleep(3)

run_arm('hip1_5700', {'HIP_VISIBLE_DEVICES': '1', 'ROCR_VISIBLE_DEVICES': '1'})
run_arm('hip2_igpu', {'HIP_VISIBLE_DEVICES': '2', 'ROCR_VISIBLE_DEVICES': '2'})
run_arm('hip02', {'HIP_VISIBLE_DEVICES': '0,2', 'ROCR_VISIBLE_DEVICES': '0,2'})
run_arm('hip01', {'HIP_VISIBLE_DEVICES': '0,1', 'ROCR_VISIBLE_DEVICES': '0,1'})
run_arm('hip12', {'HIP_VISIBLE_DEVICES': '1,2', 'ROCR_VISIBLE_DEVICES': '1,2'})
hb('WROTE why2_w30.json')
print('DONE')
