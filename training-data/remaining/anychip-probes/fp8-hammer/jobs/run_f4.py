import subprocess, os, base64, sys
DIR = os.path.expanduser("~/fp8-hammer")
SRC = base64.b64decode("""TRAINING_PAYLOAD payloads/065009ffa9bb1e4b.b64.txt""")
open(os.path.join(DIR, "fp8torch.py"), "wb").write(SRC)
env = dict(os.environ); env["TENSILE_AUTO_GSU_ALGO"] = "1"
r = subprocess.run([os.path.expanduser("~/torch211-venv/bin/python"), os.path.join(DIR, "fp8torch.py"), "f4"],
                   capture_output=True, text=True, timeout=3000, env=env)
print((r.stdout or "")[-4000:], flush=True)
print("STDERR:", (r.stderr or "")[-2000:], flush=True)
print("[torch f4 rc=" + str(r.returncode) + "]", flush=True)
