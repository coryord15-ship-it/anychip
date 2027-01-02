import subprocess
def run(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=60)
    return (r.stdout + r.stderr).strip()
print("FIND_BLEND:", run("find ~ -maxdepth 3 -name 'pullback_master.blend' -exec ls -la {} \\; 2>/dev/null"), flush=True)
print("GEN_LISTING:", run("ls -la ~/pullback-gemini-paste/"), flush=True)
print("[done] gemini-findblend")
