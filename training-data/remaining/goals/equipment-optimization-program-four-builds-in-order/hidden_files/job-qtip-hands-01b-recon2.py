import subprocess
def run(cmd, t=60):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
        return (r.stdout + r.stderr)
    except Exception as e:
        return f"ERR {e}"
print("=== port/process ===")
print(run("ss -tln 2>/dev/null | grep -E ':8080|:8799'; pgrep -af llama-server || echo NO_LLAMA_SERVER")[:800])
print("=== GPU baseline (VRAM used per device) ===")
print(run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU|Used' | head -12")[:1200])
print("=== phases files ===")
print(run("ls ~/joe-link/opt-*-phases.json")[:800])
print("=== tab wiring lines ===")
src = open("~/joe-link/joe-link-linux.py").read()
for i, l in enumerate(src.split("\n")):
    s = l.strip()
    if ("OPTKEYS" in s or "tabOpt" in s or "pageOpt" in s or "show('opt" in s
        or ("if key not in" in s and ("fsr" in s or "qtip" in s))
        or "fsr:'" in s or 'fsr:"' in s):
        print(f"{i}: {s[:200]}")
print("[done] qtip-hands-01b-recon2")
