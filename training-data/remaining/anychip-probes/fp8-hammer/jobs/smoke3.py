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
]
out = open(DIR + "/results/smoke3.txt", "w")
for c in cells:
    out.write("=== CELL " + " ".join(c) + "\n"); out.flush()
    try:
        r = subprocess.run([DIR+"/fp8bench"]+c, capture_output=True, text=True, timeout=300, env=env)
        for ln in (r.stdout or "").splitlines():
            if ln.startswith('{"mode"') and '"header"' not in ln:
                out.write(ln + "\n")
        out.write("[rc=" + str(r.returncode) + "] stderr_tail: " + (r.stderr or "")[-200:].replace("\n"," | ") + "\n"); out.flush()
    except subprocess.TimeoutExpired:
        out.write("[TIMEOUT 300s]\n"); out.flush()
out.close()
print(open(DIR + "/results/smoke3.txt").read(), flush=True)
print("SMOKE3 DONE", flush=True)
