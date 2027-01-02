# build_combined.py -- embed combined-grid-cache.py into its
# launcher as base64 -> combined-job.py (the submitted file).
import base64
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
payload = (HERE / "combined-grid-cache.py").read_bytes()
launcher = (HERE / "combined-launcher.py").read_text()
b64 = base64.b64encode(payload).decode()
assert "__B64__" in launcher
out = launcher.replace("__B64__", b64)
(HERE / "combined-job.py").write_text(out)
print(f"combined-job.py: {len(out)} bytes")
