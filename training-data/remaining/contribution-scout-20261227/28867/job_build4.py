import os, subprocess, sys, time, shutil

SDK = r"D:\strata-test-20261220\.rocm-win\Lib\site-packages\_rocm_sdk_devel"
SCRIPTS = r"D:\strata-test-20261220\.rocm-win\Scripts"
BASE = r"D:\tools\llama-28867"
SRC = os.path.join(BASE, "src")
VCVARS = r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"

def run(cmd, timeout=600, cwd=None):
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd)
        out = ((r.stdout or "") + (r.stderr or ""))
        print(out[-6000:])
        print(f"[rc={r.returncode} {time.time()-t0:.0f}s]")
        return r.returncode
    except subprocess.TimeoutExpired:
        print(f"[TIMEOUT after {timeout}s]")
        return -99
    except Exception as e:
        print("ERR", e)
        return -1

def bat(name, lines):
    p = os.path.join(BASE, name)
    with open(p, "w") as f:
        f.write("\r\n".join(lines) + "\r\n")
    return p

os.makedirs(BASE, exist_ok=True)
for _d in ("build-stock", "build-raised"):
    _p = os.path.join(BASE, _d)
    if os.path.isdir(_p):
        shutil.rmtree(_p, ignore_errors=True)

print("=== compiler probe ===")
cands = [
    os.path.join(SDK, "bin", "bin", "clang++.exe"),
    os.path.join(SDK, "bin", "clang++.exe"),
    os.path.join(SCRIPTS, "amdclang++.exe"),
]
CC = os.path.join(SCRIPTS, "amdclang.exe")
CXX = None
for c in cands:
    print(c, os.path.exists(c))
    if CXX is None and os.path.exists(c):
        CXX = c
print("CXX =", CXX)
print("hipcc version:")
run([os.path.join(SCRIPTS, "hipcc.exe"), "--version"], timeout=60)

print("=== clone b13721 ===")
if not os.path.exists(os.path.join(SRC, "CMakeLists.txt")):
    rc = run(["git", "clone", "--depth", "1", "--branch", "b13721",
              "https://github.com/ggml-org/llama.cpp", SRC], timeout=1500)
    if rc != 0:
        print("CLONE FAILED"); sys.exit(1)
else:
    print("src exists, skipping clone")
run(["git", "-C", SRC, "rev-parse", "HEAD"], timeout=30)

print("=== patch attention.cpp (custom perf cases) ===")
att = os.path.join(SRC, "tests", "test-backend-ops", "attention.cpp")
with open(att) as f:
    txt = f.read()
if "28867" in txt:
    print("already patched")
else:
    anchor = "    // Sliding-window and dense causal masks at the same decode shapes, without the sparse hint."
    assert txt.count(anchor) == 1, f"anchor count {txt.count(anchor)}"
    cases = """    // 28867: gfx1201 WMMA dispatch band, head 256, GQA 6 (reporter's qwen35 shape).
    for (int64_t kv : {8192, 32768}) {
        for (int64_t nb : {1, 4, 8, 9, 16, 24, 32, 33, 48}) {
            test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, kv, nb, true));
        }
    }
    for (int64_t kv : {131072}) {
        for (int64_t nb : {1, 8, 9, 16, 32, 33}) {
            test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, kv, nb, true));
        }
    }
    // 28867 F16 KV control at the reporter's context.
    for (int64_t nb : {1, 8, 9, 16, 32, 33}) {
        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 4, {6, 1}, 131072, nb, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_F16, GGML_TYPE_F16));
    }

"""
    txt = txt.replace(anchor, cases + anchor)
    with open(att, "w") as f:
        f.write(txt)
    print("patched OK")

def configure(bdir):
    lines = [
        "@echo off",
        f'call "{VCVARS}" >nul 2>&1',
        f'set "ROCM_PATH={SDK}"',
        f'set "HIP_PATH={SDK}"',
        f'set "PATH={SDK}\\bin;{SCRIPTS};%PATH%"',
        f'cmake -S "{SRC}" -B "{bdir}" -G Ninja -DCMAKE_BUILD_TYPE=Release '
        f'-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201 -DCMAKE_C_COMPILER="{CC}" -DCMAKE_CXX_COMPILER="{CXX}" '
        f'-DCMAKE_CXX_FLAGS="--rocm-device-lib-path=D:/strata-test-20261220/.rocm-win/Lib/site-packages/_rocm_sdk_devel/lib/llvm/amdgcn/bitcode" -DLLAMA_CURL=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF',
        "exit /b %ERRORLEVEL%",
    ]
    return bat("configure-" + os.path.basename(bdir) + ".bat", lines)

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
    return bat("build-" + os.path.basename(bdir) + ".bat", lines)

print("=== configure stock ===")
bs = os.path.join(BASE, "build-stock")
rc = run(["cmd", "/c", configure(bs)], timeout=600)
if rc != 0:
    print("CONFIGURE STOCK FAILED"); sys.exit(1)
print("=== build stock ===")
rc = run(["cmd", "/c", build(bs)], timeout=3300)
exe_s = None
for root, dirs, files in os.walk(bs):
    if "test-backend-ops.exe" in files:
        exe_s = os.path.join(root, "test-backend-ops.exe")
print("STOCK EXE:", exe_s, os.path.getsize(exe_s) if exe_s else None)
if not exe_s:
    print("STOCK BUILD FAILED"); sys.exit(1)

print("=== patch fattn.cu threshold 16 -> 64 ===")
fattn = os.path.join(SRC, "ggml", "src", "ggml-cuda", "fattn.cu")
with open(fattn) as f:
    ftxt = f.read()
old = "(Q->ne[0] <= 128 ? 8 : 16)"
print("occurrences:", ftxt.count(old))
assert ftxt.count(old) == 1
with open(fattn, "w") as f:
    f.write(ftxt.replace(old, "(Q->ne[0] <= 128 ? 8 : 64)"))
print("patched")

print("=== configure raised ===")
br = os.path.join(BASE, "build-raised")
rc = run(["cmd", "/c", configure(br)], timeout=600)
if rc != 0:
    print("CONFIGURE RAISED FAILED"); sys.exit(1)
print("=== build raised ===")
rc = run(["cmd", "/c", build(br)], timeout=3300)
exe_r = None
for root, dirs, files in os.walk(br):
    if "test-backend-ops.exe" in files:
        exe_r = os.path.join(root, "test-backend-ops.exe")
print("RAISED EXE:", exe_r, os.path.getsize(exe_r) if exe_r else None)

print("=== restore fattn.cu ===")
with open(fattn) as f:
    ftxt = f.read()
with open(fattn, "w") as f:
    f.write(ftxt.replace("(Q->ne[0] <= 128 ? 8 : 64)", old))
run(["git", "-C", SRC, "diff", "--stat"], timeout=30)
print("BUILD JOB DONE")
