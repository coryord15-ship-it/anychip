import subprocess, os
wl = os.path.expanduser('~/wave4-llama/build/bin')
h = subprocess.run([f'{wl}/llama-server', '--help'], capture_output=True, text=True, timeout=60)
for ln in (h.stdout + h.stderr).splitlines():
    if 'cache-type' in ln.lower() or 'flash-attn' in ln.lower():
        print('H:', ln.strip()[:250], flush=True)
print('DONE', flush=True)
