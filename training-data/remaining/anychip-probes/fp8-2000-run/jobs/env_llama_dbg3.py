#!/usr/bin/env python3
import os, subprocess, time
MODEL = '/mnt/nvme-stage/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/Particle-Muse-Glimmer-1.5-30B-Q3_K_M.gguf'
CLI = os.path.expanduser('~/wave4-llama/build/bin/llama-cli')
for ngl in ('0',):
    w0 = time.time()
    try:
        p = subprocess.run([CLI, '-m', MODEL, '-ngl', ngl, '-c', '256', '-p', 'The capital of France is', '-n', '4', '--no-display-prompt'],
                           capture_output=True, text=True, timeout=600)
        print(f'ngl={ngl}: rc={p.returncode} wall={time.time() - w0:.1f}s out_tail={p.stdout[-200:]!r} err_tail={p.stderr[-500:]!r}', flush=True)
    except subprocess.TimeoutExpired:
        print(f'ngl={ngl}: TIMEOUT after {time.time() - w0:.0f}s', flush=True)
