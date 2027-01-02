import os, re, subprocess, sys, time

SDK = r"D:\strata-test-20261220\.rocm-win\Lib\site-packages\_rocm_sdk_devel"
SCRIPTS = r"D:\strata-test-20261220\.rocm-win\Scripts"
BASE = r"D:\tools\llama-28867"
SRC = os.path.join(BASE, "src")
VCVARS = r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"

def run(cmd, timeout=600, cwd=None, env=None, tail=3000):
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        out = ((r.stdout or "") + (r.stderr or ""))
        print(out[-tail:])
        print(f"[rc={r.returncode} {time.time()-t0:.0f}s]")
        return r.returncode, out
    except subprocess.TimeoutExpired:
        print(f"[TIMEOUT after {timeout}s]")
        return -99, ""

def build(bdir):
    lines = [
        "@echo off",
        f'call "{VCVARS}" >nul 2>&1',
        f'set "ROCM_PATH={SDK}"',
        f'set "HIP_PATH={SDK}"',
        f'set "PATH={SDK}\\bin;{SCRIPTS};%PATH%"',
        f'cmake --build "{bdir}" --target test-backend-ops -j 8',
        "exit /b %ERRORLEVEL%",
    ]
    p = os.path.join(BASE, "rebuild-" + os.path.basename(bdir) + ".bat")
    with open(p, "w") as f:
        f.write("\r\n".join(lines) + "\r\n")
    return run(["cmd", "/c", p], timeout=1800)

print("=== patch custom cases to explicit Q8_0 ===")
att = os.path.join(SRC, "tests", "test-backend-ops", "attention.cpp")
with open(att) as f:
    txt = f.read()
old = "test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, kv, nb, true));"
new = "test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));"
print("occurrences:", txt.count(old))
if txt.count(old) == 2:
    txt = txt.replace(old, new)
    with open(att, "w") as f:
        f.write(txt)
    print("patched to Q8_0")
elif "GGML_TYPE_Q8_0, GGML_TYPE_Q8_0" in txt:
    print("already Q8_0")
else:
    print("UNEXPECTED STATE"); sys.exit(1)

print("=== rebuild stock ===")
rc, _ = build(os.path.join(BASE, "build-stock"))
if rc != 0:
    print("STOCK REBUILD FAILED"); sys.exit(1)

print("=== patch fattn 16->64, rebuild raised, restore ===")
fattn = os.path.join(SRC, "ggml", "src", "ggml-cuda", "fattn.cu")
with open(fattn) as f:
    ftxt = f.read()
old_t = "(Q->ne[0] <= 128 ? 8 : 16)"
assert ftxt.count(old_t) == 1, ftxt.count(old_t)
with open(fattn, "w") as f:
    f.write(ftxt.replace(old_t, "(Q->ne[0] <= 128 ? 8 : 64)"))
rc, _ = build(os.path.join(BASE, "build-raised"))
with open(fattn) as f:
    ftxt = f.read()
with open(fattn, "w") as f:
    f.write(ftxt.replace("(Q->ne[0] <= 128 ? 8 : 64)", old_t))
print("fattn restored; raised build rc:", rc)
if rc != 0:
    print("RAISED REBUILD FAILED"); sys.exit(1)

print("=== hipInfo device order ===")
r = subprocess.run([os.path.join(SCRIPTS, "hipInfo.exe")], capture_output=True, text=True, timeout=120)
names, cur = [], None
for line in (r.stdout or "").split("\n"):
    m = re.match(r"device#\s+(\d+)", line)
    if m:
        cur = int(m.group(1))
    m2 = re.match(r"Name:\s+(.+)", line)
    if m2 and cur is not None:
        names.append((cur, m2.group(1).strip())); cur = None
print(names)
HIPIDX = str([i for i, n in names if "9070" in n][0])
print("HIP_VISIBLE_DEVICES =", HIPIDX)

env = os.environ.copy()
env["HIP_VISIBLE_DEVICES"] = HIPIDX
env["PATH"] = os.path.join(SDK, "bin") + ";" + SCRIPTS + ";" + env.get("PATH", "")
PAT = r"nr23=\[6,1\],kv=(8192|32768|131072),nb=[0-9]+,.*type_K=q8_0"

def run_perf(tag, label):
    exe = os.path.join(BASE, f"build-{tag}", "bin", "test-backend-ops.exe")
    cmd = [exe, "perf", "-b", "ROCm0", "-o", "FLASH_ATTN_EXT", "-p", PAT]
    print(f"--- RUN {tag} {label}")
    rc, out = run(cmd, timeout=2400, cwd=os.path.dirname(exe), env=env, tail=100000)
    with open(os.path.join(BASE, f"bench-q8-{tag}-{label}.txt"), "w") as f:
        f.write(out)
    n = out.count("FLASH_ATTN_EXT")
    print(f"rows: {n}")
    return out

run_perf("stock", "cold")
for i in (1, 2, 3):
    run_perf("stock", f"run{i}")
for i in (1, 2, 3):
    run_perf("raised", f"run{i}")

print("=== leftover processes ===")
r = subprocess.run(["tasklist", "/FI", "IMAGENAME eq test-backend-ops.exe"], capture_output=True, text=True, timeout=30)
print(r.stdout)
print("Q8 JOB DONE")
