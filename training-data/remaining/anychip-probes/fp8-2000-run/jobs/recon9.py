#!/usr/bin/env python3
"""Session 9 recon (CPU only, fast): output-dir state, llama cache types,
model inventory, wave4-llama tree, gguf-py availability."""
import json, os, subprocess, glob

R = {}
out = os.path.expanduser('~/fp8-2000-run-out')
R['outdir'] = {os.path.basename(p): os.path.getsize(p) for p in sorted(glob.glob(out + '/*'))}
srv = os.path.expanduser('~/wave4-llama/build/bin/llama-server')
R['llama_server_exists'] = os.path.exists(srv)
if R['llama_server_exists']:
    try:
        h = subprocess.run([srv, '--help'], capture_output=True, text=True, timeout=30).stdout
        R['cache_help'] = [l.strip()[:160] for l in h.splitlines() if 'cache-type' in l or 'cache_type' in l]
        R['spec_help'] = [l.strip()[:120] for l in h.splitlines() if 'speculative' in l.lower() or 'draft' in l.lower()][:8]
        R['fa_help'] = [l.strip()[:120] for l in h.splitlines() if 'flash' in l.lower()][:4]
    except Exception as ex:
        R['help_err'] = str(ex)[:200]
cli = os.path.expanduser('~/wave4-llama/build/bin/llama-cli')
R['llama_cli_exists'] = os.path.exists(cli)
R['wave4_src'] = sorted(os.path.basename(p) for p in glob.glob(os.path.expanduser('~/wave4-llama/examples/eval-callback/*')) + glob.glob(os.path.expanduser('~/wave4-llama/**/fp8cap*'), recursive=True))[:20]
R['gguf_py'] = os.path.exists(os.path.expanduser('~/wave4-llama/gguf-py/gguf/__init__.py'))
inv = {}
for root in ('/mnt/nvme-stage/models', os.path.expanduser('~/models')):
    if os.path.isdir(root):
        for p in sorted(glob.glob(root + '/**/*.gguf', recursive=True)):
            inv[p] = os.path.getsize(p)
        for p in sorted(glob.glob(root + '/*')):
            if os.path.isdir(p): inv[p + '/'] = sum(os.path.getsize(f) for f in glob.glob(p + '/**/*', recursive=True) if os.path.isfile(f))
R['models'] = inv
try:
    df = subprocess.run(['df', '-h', '/mnt/nvme-stage', os.path.expanduser('~')], capture_output=True, text=True, timeout=15).stdout
    R['df'] = df.strip().splitlines()[-2:]
except Exception as ex:
    R['df_err'] = str(ex)[:120]
print(json.dumps(R, indent=1)[:7800], flush=True)
print('DONE', flush=True)
