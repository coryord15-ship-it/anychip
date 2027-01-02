import subprocess, os
DIR = os.path.expanduser("~/fp8-hammer")
env = dict(os.environ); env["TENSILE_AUTO_GSU_ALGO"] = "1"
cells = [
 ["pick","e4m3","NT","512","512","4096"],
 ["pick","e4m3","NN","512","512","4096"],
 ["pick","e5m2","TN","128","128","16384"],
 ["pick","bf16","NT","512","512","4096"],
 ["census","e4m3","NN","2048","2048","4096"],
 ["census","e4m3","NT","2048","2048","4096"],
 ["wsflip","e4m3","NT","16","2","1048576"],
 ["batch","e4m3","NT","16","1","3","139776","full"],
 ["splitk","e4m3","512","512","4096","8","fp16"],
 ["pickidx","e4m3","NT","128","128","4096","0"],
]
for c in cells:
    print("=== CELL " + " ".join(c), flush=True)
    try:
        r = subprocess.run([DIR+"/fp8bench"]+c, capture_output=True, text=True, timeout=300, env=env)
        for ln in (r.stdout or "").splitlines():
            if '"progress"' not in ln and '"header"' not in ln:
                print(ln, flush=True)
        err = (r.stderr or "").strip()
        if err: print("STDERR: " + err[-500:], flush=True)
        print("[rc=" + str(r.returncode) + "]", flush=True)
    except subprocess.TimeoutExpired:
        print("[TIMEOUT 300s]", flush=True)
print("SMOKE2 DONE", flush=True)
