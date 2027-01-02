# Build the 5700 XT surrounding-sanity job: same repro script, device filter
# switched to the 5700 XT by name, check mode only, n=5000, stock env.
import pathlib

here = pathlib.Path(__file__).parent
repro = (here / "repro18474.py").read_text()
old = '"9070" in n or "1201" in n'
assert old in repro
variant = repro.replace(old, '"5700" in n or "1010" in n')

body = '''
import json, os, subprocess, sys

PY = r"D:\\tools\\fix193658-nightly-venv\\Scripts\\python.exe"
WORK = r"D:\\tools\\repro-18474"
os.makedirs(WORK, exist_ok=True)
SCRIPT = os.path.join(WORK, "repro18474_5700.py")
with open(SCRIPT, "w", encoding="utf-8") as f:
    f.write(__SRC__)

def emit(kind, **kw):
    print(json.dumps({"kind": kind, **kw}), flush=True)

p = subprocess.run([PY, SCRIPT, "--mode", "check", "--n", "5000"],
                   capture_output=True, text=True, timeout=900)
emit("sanity5700", rc=p.returncode,
     out=(p.stdout or "").strip().splitlines()[-8:],
     err=(p.stderr or "").strip().splitlines()[-4:])
print("PROGRESS label=sanity5700 done=1 total=1 value=done", flush=True)
'''
body = body.replace("__SRC__", repr(variant))
out = here / "sanity5700_job_filled.py"
out.write_text(body)
print("wrote", out, len(body), "chars")
