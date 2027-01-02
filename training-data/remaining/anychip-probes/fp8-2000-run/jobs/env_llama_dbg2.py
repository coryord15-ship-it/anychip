#!/usr/bin/env python3
import os, subprocess, time
MODEL = '/mnt/nvme-stage/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/Particle-Muse-Glimmer-1.5-30B-Q3_K_M.gguf'
CLI = os.path.expanduser('~/wave4-llama/build/bin/llama-cli')
w0 = time.time()
p = subprocess.run([CLI, '-m', MODEL, '-ngl', '99', '-c', '512', '-p', 'The capital of France is', '-n', '8', '--no-display-prompt'],
                   capture_output=True, text=True, timeout=300)
print(f'rc={p.returncode} wall={time.time() - w0:.1f}s')
print('STDOUT tail:', p.stdout[-400:])
print('STDERR tail:', p.stderr[-1200:])
