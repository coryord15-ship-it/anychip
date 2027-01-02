# build_crsm_ab2.py -- embed crsm-v2-ab2.py into the launcher
# as base64 -> crsm-v2-ab2-job.py (the submitted file).
import base64
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
payload = (HERE / "crsm-v2-ab2.py").read_bytes()
launcher = (HERE / "combined-launcher.py").read_text()
b64 = base64.b64encode(payload).decode()
assert "__B64__" in launcher
out = launcher.replace("__B64__", b64)
(HERE / "crsm-v2-ab2-job.py").write_text(out)
print(f"crsm-v2-ab2-job.py: {len(out)} bytes")
