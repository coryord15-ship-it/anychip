# build_combined_cold.py -- embed combined-cold.py into the
# launcher -> combined-cold-job.py (the submitted file).
import base64
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
payload = (HERE / "combined-cold.py").read_bytes()
launcher = (HERE / "combined-launcher.py").read_text()
b64 = base64.b64encode(payload).decode()
assert "__B64__" in launcher
out = launcher.replace("__B64__", b64)
(HERE / "combined-cold-job.py").write_text(out)
print(f"combined-cold-job.py: {len(out)} bytes")
