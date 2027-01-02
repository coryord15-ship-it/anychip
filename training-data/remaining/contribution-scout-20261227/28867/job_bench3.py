import os, re, subprocess, sys, time, json

SDK = r"D:\strata-test-20261220\.rocm-win\Lib\site-packages\_rocm_sdk_devel"
SCRIPTS = r"D:\strata-test-20261220\.rocm-win\Scripts"
BASE = r"D:\tools\llama-28867"
EXES = {
    "stock": os.path.join(BASE, "build-stock", "bin", "test-backend-ops.exe"),
    "raised": os.path.join(BASE, "build-raised", "bin", "test-backend-ops.exe"),
}

print("=== hipInfo device order ===")
r = subprocess.run([os.path.join(SCRIPTS, "hipInfo.exe")], capture_output=True, text=True, timeout=120)
names = []
cur = None
for line in (r.stdout or "").split("\n"):
    m = re.match(r"device#\s+(\d+)", line)
    if m:
        cur = int(m.group(1))
    m2 = re.match(r"Name:\s+(.+)", line)
    if m2 and cur is not None:
        names.append((cur, m2.group(1).strip()))
        cur = None
print(names)
idx9070 = [i for i, n in names if "9070" in n]
assert idx9070, "9070 XT not found in HIP enumeration"
HIPIDX = str(idx9070[0])
print("HIP_VISIBLE_DEVICES =", HIPIDX)

env = os.environ.copy()
env["HIP_VISIBLE_DEVICES"] = HIPIDX
env["PATH"] = os.path.join(SDK, "bin") + ";" + SCRIPTS + ";" + env.get("PATH", "")

def run_perf(tag, exe, label, timeout=1500):
    t0 = time.time()
    cmd = [exe, "perf", "-b", "ROCm0", "-o", "FLASH_ATTN_EXT", "-p", "hsk=256"]
    print(f"--- RUN {label}: {' '.join(cmd)}")
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           cwd=os.path.dirname(exe), env=env)
        out = (r.stdout or "") + (r.stderr or "")
        print(f"[rc={r.returncode} {time.time()-t0:.0f}s outlen={len(out)}]")
    except subprocess.TimeoutExpired:
        out = ""
        print(f"[TIMEOUT {timeout}s]")
    fn = os.path.join(BASE, f"bench-{tag}-{label}.txt")
    with open(fn, "w") as f:
        f.write(out)
    print(out)
    return out

# cold/warmup run on stock (kept, labeled cold)
run_perf("stock", EXES["stock"], "cold")
for i in (1, 2, 3):
    run_perf("stock", EXES["stock"], f"run{i}")
for i in (1, 2, 3):
    run_perf("raised", EXES["raised"], f"run{i}")

print("=== leftover processes ===")
r = subprocess.run(["tasklist", "/FI", "IMAGENAME eq test-backend-ops.exe"],
                   capture_output=True, text=True, timeout=30)
print(r.stdout)
print("BENCH JOB DONE")
