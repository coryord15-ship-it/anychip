import glob, json, os, subprocess

BASE = r"D:\tools\bisect30039"
SRC = os.path.join(BASE, "src")
BUILD = os.path.join(BASE, "build")
MODEL = r"D:\models\work\bisect30039\Qwen3.5-9B-Q4_K_M.gguf"
SDK = r"D:\tools\sdk-assembled"
VCVARS = r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"

def out(kind, **kw):
    print("RESULT " + json.dumps({"kind": kind, **kw}), flush=True)

def listdir(p, n=40):
    try:
        return sorted(os.listdir(p))[:n]
    except Exception as e:
        return [f"ERR {e}"]

# Probe the pre-assembled SDK
out("sdk_top", items=listdir(SDK))
out("sdk_include_vulkan_h", v=os.path.isfile(os.path.join(SDK, "Include", "vulkan", "vulkan.h")))
out("sdk_lib", items=listdir(os.path.join(SDK, "Lib"), 20))
out("sdk_bin_glslc", v=os.path.isfile(os.path.join(SDK, "Bin", "glslc.exe")))
spirv_cfg = []
for dp, dns, fns in os.walk(SDK):
    if dp.count("\\") - SDK.count("\\") > 4:
        dns[:] = []
    for f in fns:
        if f.lower() == "spirv-headersconfig.cmake":
            spirv_cfg.append(os.path.join(dp, f))
out("sdk_spirv_config", hits=spirv_cfg[:4])

def run_bat(name, lines, timeout):
    bat = os.path.join(BASE, name)
    with open(bat, "w") as f:
        f.write("@echo off\r\n")
        f.write(f'call "{VCVARS}" >nul 2>&1\r\n')
        f.write(f'set "VULKAN_SDK={SDK}"\r\n')
        f.write(f'set "PATH={SDK}\\Bin;D:\\tools\\vsdk-extract\\Bin;%PATH%"\r\n')
        f.write(f'set "CMAKE_PREFIX_PATH={SDK}"\r\n')
        for ln in lines:
            f.write(ln + "\r\n")
        f.write("exit /b %ERRORLEVEL%\r\n")
    try:
        r = subprocess.run(["cmd", "/c", bat], capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired as e:
        so = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        se = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        return "TIMEOUT", so + se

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
            row = json.loads(r.stdout)[-1]
            results[p] = {"ts": row["avg_ts"], "gpu": row["gpu_info"], "commit": row["build_commit"]}
        except Exception as e:
            results[p] = {"error": str(e)[:200]}
    out("ab_bench", sha=sha_label, results=results)

for sha in ["fc82583e65ad753710fbd69a9244d9a35dca667a", "77d554b26d88c96a3dbc0e685233312f064c93ee"]:
    rc, txt = run_bat(f"co-{sha[:7]}.bat", [f'git -C "{SRC}" checkout -q {sha}',
                                            f'git -C "{SRC}" rev-parse HEAD'], 180)
    out("checkout", sha=sha[:9], rc=str(rc), tail=txt.strip()[-200:])
    if not os.path.isfile(os.path.join(BUILD, "build.ninja")):
        rc, txt = run_bat("configure.bat",
                          [f'cmake -S "{SRC}" -B "{BUILD}" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DLLAMA_CURL=OFF'],
                          1200)
        out("configure", rc=str(rc), tail=txt.strip()[-600:])
    rc, txt = run_bat(f"build-{sha[:7]}.bat",
                      [f'cmake --build "{BUILD}" --target llama-bench -j 8'], 3300)
    exe_ok = os.path.isfile(os.path.join(BUILD, "bin", "llama-bench.exe"))
    out("build", sha=sha[:9], rc=str(rc), exe_present=exe_ok, tail=txt.strip()[-600:])
    if exe_ok and str(rc) == "0":
        bench(sha[:9])
    print(f"PROGRESS label=ab2 done={1 if sha.startswith('fc') else 2} total=2 value={sha[:7]}", flush=True)
print("PROGRESS label=ab2 done=2 total=2 value=done", flush=True)
