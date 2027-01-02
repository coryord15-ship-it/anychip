import os, glob, subprocess
out = os.path.expanduser('~/fp8-2000-run-out')
print('emul_gpu1.json:', os.path.exists(f'{out}/emul_gpu1.json'),
      os.path.getsize(f'{out}/emul_gpu1.json') if os.path.exists(f'{out}/emul_gpu1.json') else None, flush=True)
print('out_dir:', sorted(os.listdir(out))[:50], flush=True)
wl = os.path.expanduser('~/wave4-llama')
print('wave4-llama:', os.listdir(wl) if os.path.exists(wl) else 'MISSING', flush=True)
for p in ('src/include', 'include', 'ggml/include', 'build/bin', 'gguf-py'):
    print(p, os.path.exists(f'{wl}/{p}'), flush=True)
print('gguf-py finds:', glob.glob(os.path.expanduser('~/wave4-llama/**/gguf/__init__.py'), recursive=True)[:3], flush=True)
print('home gguf finds:', glob.glob(os.path.expanduser('~/**/gguf-py/gguf/__init__.py'), recursive=True)[:3], flush=True)
h = subprocess.run([f'{wl}/build/bin/llama-server', '--help'], capture_output=True, text=True)
for ln in (h.stdout + h.stderr).splitlines():
    if any(k in ln.lower() for k in ('cache-type', 'spec-type', 'flash')):
        print('HELP:', ln.strip()[:160], flush=True)
print('DONE', flush=True)
