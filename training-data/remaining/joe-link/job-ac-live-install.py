import subprocess, os, sys

d = os.path.expanduser("~/anychip-live")
def run(cmd, **kw):
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=d, capture_output=True, text=True, **kw)
    out = (r.stdout + r.stderr).strip().splitlines()
    for line in out[-6:]:
        print("  ", line, flush=True)
    print("   exit", r.returncode, flush=True)
    return r

r = run([sys.executable, "-m", "venv", ".venv"], timeout=300)
if r.returncode != 0:
    print("VENV FAILED", flush=True); sys.exit(1)
pip = os.path.join(d, ".venv", "bin", "pip")
r = run([pip, "install", "-e", ".[dev]"], timeout=1200)
if r.returncode != 0:
    print("INSTALL FAILED", flush=True); sys.exit(1)
ac = os.path.join(d, ".venv", "bin", "anychip")
r = run([ac, "--version"], timeout=120)
print("done", flush=True)
