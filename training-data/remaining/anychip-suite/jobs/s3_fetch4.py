import os, sys
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(_VENV):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
import json, subprocess
OUT = os.path.expanduser("~/battery-out")
r = json.load(open(os.path.join(OUT, 's3_c1b.json')))
print("c1b rcs:", json.dumps({k: v['rc'] for k, v in r.items()}), flush=True)
p = subprocess.run("./vk_lab gemm gemm_nn.spv 2048 2048 512 2 0 - 0 0 0",
                   shell=True, capture_output=True, text=True, timeout=300,
                   cwd=os.path.join(OUT, "s3", "c1work"))
print("manual rc:", p.returncode, flush=True)
print("manual out:", (p.stdout + p.stderr)[-500:], flush=True)
p = subprocess.run("./vk_lab gemm gemm_nn.spv 1024 1024 1024 2 0 - 0 0 0",
                   shell=True, capture_output=True, text=True, timeout=300,
                   cwd=os.path.join(OUT, "s3", "c1work"))
print("1024 sanity rc:", p.returncode, "tail:", (p.stdout + p.stderr).strip().splitlines()[-2:], flush=True)
