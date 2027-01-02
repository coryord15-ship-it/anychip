import subprocess, os, sys, json

d = os.path.expanduser("~/anychip-live")
ac = os.path.join(d, ".venv", "bin", "anychip")

def run(cmd, timeout=300):
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=d, capture_output=True, text=True, timeout=timeout)
    print("exit", r.returncode, flush=True)
    return r

r = run([ac, "deps", "check"])
lines = (r.stdout + r.stderr).strip().splitlines()
print("deps check output lines:", len(lines), flush=True)
for line in lines[:60]:
    print("  ", line, flush=True)
if len(lines) > 60:
    print("   ... (", len(lines) - 60, "more lines)", flush=True)

r = run([ac, "deps", "check", "--json"])
try:
    data = json.loads(r.stdout)
    print("json type:", type(data).__name__, flush=True)
    if isinstance(data, dict):
        for k, v in data.items():
            if isinstance(v, list):
                print(f"  {k}: {len(v)} entries", flush=True)
                for item in v:
                    print("    ", json.dumps(item)[:220], flush=True)
            else:
                print(f"  {k}: {str(v)[:220]}", flush=True)
    elif isinstance(data, list):
        print("  entries:", len(data), flush=True)
        for item in data:
            print("    ", json.dumps(item)[:220], flush=True)
except Exception as e:
    print("json parse failed:", e, flush=True)
    print(r.stdout[:800], flush=True)

r = run([ac, "deps", "install", "--dry-run"])
lines = (r.stdout + r.stderr).strip().splitlines()
print("dry-run output lines:", len(lines), flush=True)
for line in lines[:60]:
    print("  ", line, flush=True)
if len(lines) > 60:
    print("   ... (", len(lines) - 60, "more lines)", flush=True)
print("done", flush=True)
