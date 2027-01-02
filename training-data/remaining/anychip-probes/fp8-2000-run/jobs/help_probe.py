import subprocess, os
wl = os.path.expanduser('~/wave4-llama/build/bin')
for tool in ('llama-server', 'llama-cli'):
    h = subprocess.run([f'{wl}/{tool}', '--help'], capture_output=True, text=True, timeout=60)
    txt = h.stdout + h.stderr
    print(f'== {tool} ({len(txt)} chars)', flush=True)
    for ln in txt.splitlines():
        low = ln.lower()
        if any(k in low for k in ('cache-type', 'flash', 'spec-type', 'draft')):
            print('H:', ln.strip()[:170], flush=True)
print('DONE', flush=True)
