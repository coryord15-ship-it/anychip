#!/usr/bin/env python3
"""Print smoke.yaml's structure (types + keys, 3 levels, truncated)."""
import subprocess

def run(cmd, timeout=120):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -99, f"HANG after {timeout}s"

rc, out = run("""python3 - <<'EOF'
import yaml
d = yaml.safe_load(open('~/joe-link/gap-probe/tune-smoke/smoke.yaml'))
def show(x, ind=0, name='root'):
    t = type(x).__name__
    if isinstance(x, dict):
        print(' '*ind + f'{name}: dict keys={list(x.keys())[:8]}')
        for k, v in list(x.items())[:4]:
            show(v, ind+2, str(k))
    elif isinstance(x, list):
        print(' '*ind + f'{name}: list len={len(x)}')
        if x:
            show(x[0], ind+2, '[0]')
    else:
        print(' '*ind + f'{name}: {t} = {str(x)[:60]}')
show(d)
EOF""")
print(out, flush=True)
print("DONE_YAML_INSPECT", flush=True)
