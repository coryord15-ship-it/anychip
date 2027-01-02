#!/usr/bin/env python3
"""Find where the problem size lives in smoke.yaml: grep raw + dump GRP[1]."""
import subprocess

def run(cmd, timeout=120):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -99, f"HANG after {timeout}s"

rc, out = run("""cd ~/joe-link/gap-probe/tune-smoke && grep -n '1024' smoke.yaml | head -8; echo ===GRP1===; python3 - <<'PYEOF'
import yaml, json
d = yaml.safe_load(open('smoke.yaml'))
g1 = d['BenchmarkProblems'][0][1]
for k, v in g1.items():
    s = json.dumps(v, default=str)
    print(k, '=>', s[:300])
PYEOF""")
print(out, flush=True)
print("DONE_YAML_INSPECT2", flush=True)
