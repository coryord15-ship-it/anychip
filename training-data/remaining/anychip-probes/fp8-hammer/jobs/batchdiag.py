import subprocess, os
DIR = os.path.expanduser("~/fp8-hammer")
env = dict(os.environ); env["TENSILE_AUTO_GSU_ALGO"] = "1"
cells = [
 ["batch","e4m3","NT","16","1","3","4","full"],
 ["batch","e4m3","NT","16","1","3","1000","full"],
 ["batch","bf16","NT","16","1","3","139776","full"],
 ["batch","e4m3","NT","128","128","4096","64","full"],
 ["batch","e4m3","NT","16","1","3","139776","bcast"],
]
for c in cells:
    print("=== CELL " + " ".join(c), flush=True)
    try:
        r = subprocess.run([DIR+"/fp8bench"]+c, capture_output=True, text=True, timeout=300, env=env)
        for ln in (r.stdout or "").splitlines():
            if ln.startswith('{"mode"') and '"header"' not in ln:
                print(ln, flush=True)
        err = (r.stderr or "")
        print("[rc=" + str(r.returncode) + "] illegal_access=" + str("illegal memory access" in err), flush=True)
    except subprocess.TimeoutExpired:
        print("[TIMEOUT]", flush=True)
print("BATCHDIAG DONE", flush=True)
