# cache-probe-launcher.py -- v1.0 agent runs jobs under the
# system Python (no torch). This launcher decodes the embedded
# cache-cliff probe and runs it under the venv Python (torch /
# ROCm), streaming its output through as this job's own.
import base64
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
VENV = r"D:\YourProject\gpu-driver-research\windows\venv-rocm10\Scripts\python.exe"
BLOB = "TRAINING_PAYLOAD payloads/dad67f7ab25382f6.b64.txt"

here = os.path.dirname(os.path.abspath(__file__))
probe = os.path.join(here, "cache_cliff_probe.py")
with open(probe, "wb") as f:
    f.write(base64.b64decode(BLOB))
os.makedirs(os.path.join(here, "results"), exist_ok=True)
print("probe interpreter:", VENV, "| exists:", os.path.isfile(VENV), flush=True)
r = subprocess.run([VENV, "-u", probe], cwd=here)
print("probe exit code:", r.returncode, flush=True)
