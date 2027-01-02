import subprocess, base64, os, sys
DIR = os.path.expanduser("~/fp8-hammer")
CPP = base64.b64decode("""TRAINING_PAYLOAD payloads/f39d3e85279e5fbb.b64.txt""")
open(DIR + "/fp8bench.cpp", "wb").write(CPP)
def sh(cmd, timeout=1200):
    print("$ " + cmd, flush=True)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    print((r.stdout or "")[-2000:], flush=True)
    print((r.stderr or "")[-2000:], flush=True)
    print("[rc=" + str(r.returncode) + "]", flush=True)
    return r.returncode
rc = sh("/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 -o " + DIR + "/fp8bench " + DIR + "/fp8bench.cpp -lhipblaslt -lamdhip64")
if rc != 0:
    print("BUILD FAILED", flush=True); sys.exit(0)
print("BUILD OK", flush=True)
env = dict(os.environ); env["TENSILE_AUTO_GSU_ALGO"] = "1"
cells = [
 ["batch","e4m3","NT","128","128","4096","64","full"],
 ["batch","e4m3","NT","16","1","3","139776","full"],
 ["batch","bf16","NT","16","1","3","139776","full"],
 ["batch","e4m3","NT","128","128","4096","1000","full"],
]
for c in cells:
    print("=== CELL " + " ".join(c), flush=True)
    try:
        r = subprocess.run([DIR+"/fp8bench"]+c, capture_output=True, text=True, timeout=300, env=env)
        for ln in (r.stdout or "").splitlines():
            if ln.startswith('{"mode"') and '"header"' not in ln:
                print(ln, flush=True)
        print("[rc=" + str(r.returncode) + "] illegal=" + str("illegal memory access" in (r.stderr or "")), flush=True)
    except subprocess.TimeoutExpired:
        print("[TIMEOUT]", flush=True)
print("REBUILD RETEST DONE", flush=True)
