# build_crsm_ab3.py -- embed crsm-v2-ab3.py into the launcher
# as base64 -> crsm-v2-ab3-job.py (the submitted file).
import base64
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
payload = (HERE / "crsm-v2-ab3.py").read_bytes()
launcher = (HERE / "combined-launcher.py").read_text()
b64 = base64.b64encode(payload).decode()
assert "__B64__" in launcher
out = launcher.replace("__B64__", b64)
(HERE / "crsm-v2-ab3-job.py").write_text(out)
print(f"crsm-v2-ab3-job.py: {len(out)} bytes")
