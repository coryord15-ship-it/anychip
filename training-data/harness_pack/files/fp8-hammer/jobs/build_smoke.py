import subprocess, base64, os, sys
DIR = os.path.expanduser("~/fp8-hammer")
os.makedirs(DIR + "/results", exist_ok=True)
CPP = base64.b64decode("""TRAINING_PAYLOAD payloads/a47498ac957130b1.b64.txt""")
open(DIR + "/fp8bench.cpp", "wb").write(CPP)
def sh(cmd, timeout=1200):
    print("$ " + cmd, flush=True)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    print((r.stdout or "")[-3000:], flush=True)
    print((r.stderr or "")[-3000:], flush=True)
    print("[rc=" + str(r.returncode) + "]", flush=True)
    return r.returncode
rc = sh("/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 -o " + DIR + "/fp8bench " + DIR + "/fp8bench.cpp -lhipblaslt -lamdhip64")
if rc != 0:
    print("BUILD FAILED", flush=True); sys.exit(0)
print("BUILD OK", flush=True)
env = dict(os.environ); env["TENSILE_AUTO_GSU_ALGO"] = "1"
cells = """pick e4m3 NT 512 512 4096
pick e4m3 NN 512 512 4096
pick e5m2 TN 128 128 16384
pick bf16 NT 512 512 4096
census e4m3 NN 2048 2048 4096
census e4m3 NT 2048 2048 4096
wsflip e4m3 NT 16 2 1048576
batch e4m3 NT 16 1 3 139776 full
splitk e4m3 512 512 4096 8 fp16
pickidx e4m3 NT 128 128 4096 0
"""
open(DIR + "/smoke.txt", "w").write(cells)
r = subprocess.run([DIR + "/fp8bench", "run", DIR + "/smoke.txt"], capture_output=True, text=True, timeout=900, env=env)
print(r.stdout[-6000:], flush=True)
print("STDERR:", (r.stderr or "")[-2000:], flush=True)
print("[smoke rc=" + str(r.returncode) + "]", flush=True)
r = subprocess.run([DIR + "/fp8bench", "degen", "e4m3", "NN", "one"], capture_output=True, text=True, timeout=120, env=env)
print(r.stdout[-2000:], flush=True)
print("[degen rc=" + str(r.returncode) + "]", flush=True)
print("SMOKE DONE", flush=True)
