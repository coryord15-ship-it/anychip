import json, os, subprocess, time, urllib.request, urllib.error

BASE = r"D:\tools\bisect30039"
SRC = os.path.join(BASE, "src")
BUILD = os.path.join(BASE, "build")
MODEL = r"D:\models\work\bisect30039\Qwen3.5-9B-Q4_K_M.gguf"
SDK = r"D:\tools\sdk-assembled"
VCVARS = r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
PORT = 18124
TARGET = 10890

def out(kind, **kw):
    print("RESULT " + json.dumps({"kind": kind, **kw}), flush=True)

# --- Part A: rebuild at fc82583, toggle test pair ---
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
        return "TIMEOUT", so

rc, txt = run_bat("co-fc2.bat", ['git -C "' + SRC + '" checkout -q fc82583e65ad753710fbd69a9244d9a35dca667a',
                                 'git -C "' + SRC + '" rev-parse HEAD'], 180)
out("checkout", rc=str(rc), tail=txt.strip()[-120:])
rc, txt = run_bat("build-fc2.bat", ['cmake --build "' + BUILD + '" --target llama-bench -j 8'], 3300)
out("build_fc82583", rc=str(rc), tail=txt.strip()[-300:])

exe = os.path.join(BUILD, "bin", "llama-bench.exe")
def bench_pp(env_extra, label):
    env = dict(os.environ)
    env["GGML_VK_VISIBLE_DEVICES"] = "2"
    env.update(env_extra)
    try:
        r = subprocess.run([exe, "-m", MODEL, "-p", "16384", "-n", "0", "-fa", "on",
                            "-ctk", "q4_0", "-ctv", "q4_0", "-ngl", "99", "-r", "1", "-o", "json"],
                           capture_output=True, text=True, timeout=1200, env=env)
        row = json.loads(r.stdout)[-1]
        out("toggle_bench", label=label, commit=row["build_commit"], pp16384_ts=row["avg_ts"])
    except Exception as e:
        out("toggle_bench", label=label, error=str(e)[:200])

bench_pp({}, "fc82583_control")
bench_pp({"GGML_VK_FA_SPARSE_DISABLE": "1"}, "fc82583_sparse_disabled")
print("PROGRESS label=server2 done=1 total=3 value=toggle", flush=True)

# --- Part B: server endpoint runs, -c 16384, error bodies captured ---
ENV = dict(os.environ)
ENV["GGML_VK_VISIBLE_DEVICES"] = "2"

def start_server(build_dir):
    p = subprocess.Popen([os.path.join(build_dir, "llama-server.exe"),
                          "-m", MODEL, "-c", "16384", "-ngl", "99", "-fa", "on",
                          "-ctk", "q4_0", "-ctv", "q4_0", "-np", "1", "--port", str(PORT)],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=ENV)
    t0 = time.time()
    while time.time() - t0 < 240:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
                if r.status == 200:
                    return p
        except Exception:
            pass
        if p.poll() is not None:
            return None
        time.sleep(2)
    return p

def completion(prompt):
    body = json.dumps({"prompt": prompt, "n_predict": 8, "temperature": 0}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=1200) as r:
            return json.loads(r.read()), None
    except urllib.error.HTTPError as e:
        return None, f"HTTP {e.code}: " + e.read().decode(errors="replace")[:300]

def stop(p):
    if p is None:
        return
    try:
        p.terminate()
        p.wait(timeout=30)
    except Exception:
        try:
            p.kill()
        except Exception:
            pass

readme = open(os.path.join(BASE, "src", "README.md"), errors="replace").read()
unit = readme[2000:6000] + "\n"
prompt = unit * 12

srv = start_server(os.path.join(BASE, "rel-b10455"))
if srv is None:
    out("calibration", error="server failed to start")
else:
    res, err = completion(prompt)
    if err:
        out("calibration", error=err)
    else:
        pn = res["timings"]["prompt_n"]
        out("calibration", prompt_n=pn, chars=len(prompt))
        n_chars = int(len(prompt) * (TARGET / pn))
        prompt = (unit * (n_chars // len(unit) + 1))[:n_chars]
        out("calibrated_prompt", chars=len(prompt))
    stop(srv)
time.sleep(3)

for tag in ["b10455", "b11429"]:
    srv = start_server(os.path.join(BASE, "rel-" + tag))
    if srv is None:
        out("server_run", tag=tag, error="server failed to start")
        continue
    res, err = completion(prompt)
    if err:
        out("server_run", tag=tag, error=err)
    else:
        t = res["timings"]
        out("server_run", tag=tag, prompt_n=t["prompt_n"],
            prompt_per_second=round(t["prompt_per_second"], 1),
            predicted_per_second=round(t["predicted_per_second"], 1),
            predicted_n=t["predicted_n"])
    stop(srv)
    time.sleep(3)
    print(f"PROGRESS label=server2 done=2 total=3 value={tag}", flush=True)

# --- Part C: cleanliness ---
try:
    r = subprocess.run([r"D:\tools\llamacpp-vulkan-current\llama-bench.exe", "--list-devices"],
                       capture_output=True, text=True, timeout=120)
    lines = [l.strip() for l in (r.stdout + r.stderr).splitlines() if "RX 5700 XT" in l and "MiB" in l]
    out("vram_final", lines=lines[:2])
except Exception as e:
    out("vram_final", err=str(e))
r = subprocess.run(["powershell", "-NoProfile", "-Command",
                    "Get-Process | Where-Object {$_.ProcessName -like 'llama*'} | Select-Object -ExpandProperty ProcessName"],
                   capture_output=True, text=True, timeout=60)
out("llama_procs_final", text=r.stdout.strip()[:200])
print("PROGRESS label=server2 done=3 total=3 value=done", flush=True)
