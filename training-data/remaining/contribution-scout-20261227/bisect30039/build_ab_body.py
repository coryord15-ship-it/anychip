import json, os, subprocess

BASE = r"D:\tools\bisect30039"
SRC = os.path.join(BASE, "src")
BUILD = os.path.join(BASE, "build")
MODEL = r"D:\models\work\bisect30039\Qwen3.5-9B-Q4_K_M.gguf"
VCVARS = r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
SDK_BIN = r"D:\tools\vsdk-extract\Bin"

def out(kind, **kw):
    print("RESULT " + json.dumps({"kind": kind, **kw}), flush=True)

def cmd_chain(commands, timeout, logname):
    """Run commands inside one cmd session with vcvars + SDK env, log to file."""
    log = os.path.join(BASE, logname)
    prefix = (f'call "{VCVARS}" >nul 2>&1 && '
              f'set "PATH={SDK_BIN};%PATH%" && set "VULKAN_SDK=D:\\tools\\vsdk-extract" && ')
    full = prefix + " && ".join(commands) + f' > "{log}" 2>&1'
    try:
        r = subprocess.run(["cmd", "/c", full], timeout=timeout)
        rc = r.returncode
    except subprocess.TimeoutExpired:
        rc = "TIMEOUT"
    tail = ""
    if os.path.isfile(log):
        with open(log, errors="replace") as f:
            tail = f.read()[-1200:]
    return rc, tail

def bench(sha_label):
    exe = os.path.join(BUILD, "bin", "llama-bench.exe")
    env = dict(os.environ)
    env["GGML_VK_VISIBLE_DEVICES"] = "2"
    results = {}
    for p in ["4096", "16384"]:
        try:
            r = subprocess.run([exe, "-m", MODEL, "-p", p, "-n", "0", "-fa", "on",
                                "-ctk", "q4_0", "-ctv", "q4_0", "-ngl", "99", "-r", "1", "-o", "json"],
                               capture_output=True, text=True, timeout=1200, env=env)
            data = json.loads(r.stdout)
            row = data[-1]
            results[p] = {"ts": row["avg_ts"], "gpu": row["gpu_info"], "commit": row["build_commit"]}
        except Exception as e:
            results[p] = {"error": str(e)[:200]}
    out("ab_bench", sha=sha_label, results=results)

for sha in ["fc82583e65ad753710fbd69a9244d9a35dca667a", "77d554b26d88c96a3dbc0e685233312f064c93ee"]:
    rc, tail = cmd_chain([f'git -C "{SRC}" checkout -q {sha}',
                          f'git -C "{SRC}" rev-parse HEAD'], 120, f"checkout-{sha[:7]}.log")
    out("checkout", sha=sha[:9], rc=str(rc), tail=tail.strip()[-200:])
    if not os.path.isfile(os.path.join(BUILD, "build.ninja")):
        rc, tail = cmd_chain([f'cmake -S "{SRC}" -B "{BUILD}" -G Ninja -DCMAKE_BUILD_TYPE=Release '
                              f'-DGGML_VULKAN=ON -DLLAMA_CURL=OFF'], 900, "configure.log")
        out("configure", rc=str(rc), tail=tail.strip()[-400:])
    rc, tail = cmd_chain([f'cmake --build "{BUILD}" --target llama-bench -j 8'], 3000, f"build-{sha[:7]}.log")
    exe_ok = os.path.isfile(os.path.join(BUILD, "bin", "llama-bench.exe"))
    out("build", sha=sha[:9], rc=str(rc), exe_present=exe_ok, tail=tail.strip()[-400:])
    if exe_ok and str(rc) == "0":
        bench(sha[:9])
    print(f"PROGRESS label=ab done={1 if sha.startswith('fc') else 2} total=2 value={sha[:7]}", flush=True)
print("PROGRESS label=ab done=2 total=2 value=done", flush=True)
