# build_combined_crsm.py -- embed combined-crsm-grid.py into
# its launcher as base64 -> combined-crsm-job.py.
import base64
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
payload = (HERE / "combined-crsm-grid.py").read_bytes()
launcher = (HERE / "combined-launcher.py").read_text()
b64 = base64.b64encode(payload).decode()
assert "__B64__" in launcher
out = launcher.replace("__B64__", b64)
(HERE / "combined-crsm-job.py").write_text(out)
print(f"combined-crsm-job.py: {len(out)} bytes")
