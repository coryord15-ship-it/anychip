#!/usr/bin/env python3
import os, subprocess, time
MODEL = '/mnt/nvme-stage/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/Particle-Muse-Glimmer-1.5-30B-Q3_K_M.gguf'
CLI = os.path.expanduser('~/wave4-llama/build/bin/llama-cli')
env = dict(os.environ); env['HIP_VISIBLE_DEVICES'] = '0'; env['ROCR_VISIBLE_DEVICES'] = '0'
w0 = time.time()
try:
    p = subprocess.run([CLI, '-m', MODEL, '-ngl', '99', '-c', '256', '-p', 'The capital of France is', '-n', '4', '--no-display-prompt'],
                       capture_output=True, text=True, timeout=600, env=env)
    print(f'isolated: rc={p.returncode} wall={time.time() - w0:.1f}s out_tail={p.stdout[-260:]!r} err_tail={p.stderr[-600:]!r}', flush=True)
except subprocess.TimeoutExpired:
    print(f'isolated: TIMEOUT after {time.time() - w0:.0f}s', flush=True)
