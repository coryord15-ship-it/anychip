import subprocess, os, json, re

d = os.path.expanduser("~/anychip-live")
ac = os.path.join(d, ".venv", "bin", "anychip")

def run(cmd, timeout=600):
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=d, capture_output=True, text=True, timeout=timeout)
    print("exit", r.returncode, flush=True)
    return r

r = run([ac, "run", "--help"])
helptext = r.stdout + r.stderr
for line in helptext.splitlines():
    if "stop" in line.lower() or "catalog" in line.lower() or "live" in line.lower():
        print("  help:", line.strip(), flush=True)
m = re.search(r"--stop[-_a-z]*", helptext)
stopflag = m.group(0) if m else None
print("stop flag:", stopflag, flush=True)

r = run([ac, "plan", "--catalog", "planned", "--json"])
try:
    data = json.loads(r.stdout)
    def walk(o, prefix=""):
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(v, (dict, list)):
                    print(f"  plan {prefix}{k}: {type(v).__name__} len={len(v)}", flush=True)
                else:
                    print(f"  plan {prefix}{k}: {str(v)[:160]}", flush=True)
    walk(data)
except Exception as e:
    print("plan json parse failed:", e, flush=True)
    for line in r.stdout.strip().splitlines()[:20]:
        print("  ", line, flush=True)

cmd = [ac, "run", "--catalog", "fake"]
if stopflag:
    cmd += [stopflag, "8"]
r = run(cmd, timeout=900)
lines = (r.stdout + r.stderr).strip().splitlines()
print("fake run lines:", len(lines), flush=True)
for line in lines[:25]:
    print("  ", line, flush=True)
for line in lines[-8:]:
    print("  tail:", line, flush=True)
print("done", flush=True)
