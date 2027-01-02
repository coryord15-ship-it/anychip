import json, os, subprocess, time, urllib.request

BASE = r"D:\tools\bisect30039"
MODEL = r"D:\models\work\bisect30039\Qwen3.5-9B-Q4_K_M.gguf"
PORT = 18123
TARGET = 10890

def out(kind, **kw):
    print("RESULT " + json.dumps({"kind": kind, **kw}), flush=True)

ENV = dict(os.environ)
ENV["GGML_VK_VISIBLE_DEVICES"] = "2"

def start_server(build_dir):
    exe = os.path.join(build_dir, "llama-server.exe")
    p = subprocess.Popen([exe, "-m", MODEL, "-c", "12288", "-ngl", "99", "-fa", "on",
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
    with urllib.request.urlopen(req, timeout=1200) as r:
        return json.loads(r.read())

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

# Build prompt text from the repo README (real English text), repeated
readme = open(os.path.join(BASE, "src", "README.md"), errors="replace").read()
chunk = readme[2000:6000]
unit = chunk + "\n"
prompt = unit * 12  # ~48k chars, roughly 11-12k tokens; calibrated below

# Calibration pass on the b10455 server (cold-start purity is kept for the measured runs)
srv = start_server(os.path.join(BASE, "rel-b10455"))
if srv is None:
    out("calibration", error="server failed to start")
else:
    try:
        res = completion(prompt)
        pn = res["timings"]["prompt_n"]
        out("calibration", prompt_n=pn, chars=len(prompt))
        # scale char count to hit TARGET tokens as closely as possible
        scale = TARGET / pn
        n_chars = int(len(prompt) * scale)
        prompt = (unit * (n_chars // len(unit) + 1))[:n_chars]
        out("calibrated_prompt", chars=len(prompt), expected_tokens=TARGET)
    except Exception as e:
        out("calibration", error=str(e)[:200])
    stop(srv)
time.sleep(3)

# Measured runs: fresh cold server per build, first request only (reporter's method)
for tag in ["b10455", "b11429"]:
    srv = start_server(os.path.join(BASE, "rel-" + tag))
    if srv is None:
        out("server_run", tag=tag, error="server failed to start")
        continue
    try:
        res = completion(prompt)
        t = res["timings"]
        out("server_run", tag=tag, prompt_n=t["prompt_n"],
            prompt_per_second=round(t["prompt_per_second"], 1),
            predicted_per_second=round(t["predicted_per_second"], 1),
            predicted_n=t["predicted_n"])
    except Exception as e:
        out("server_run", tag=tag, error=str(e)[:200])
    stop(srv)
    time.sleep(3)
    print(f"PROGRESS label=server done={1 if tag=='b10455' else 2} total=3 value={tag}", flush=True)

# Toggle test: does GGML_VK_FA_SPARSE_DISABLE=1 restore the fc82583 build?
exe = os.path.join(BASE, "build", "bin", "llama-bench.exe")
env2 = dict(ENV)
env2["GGML_VK_FA_SPARSE_DISABLE"] = "1"
try:
    r = subprocess.run([exe, "-m", MODEL, "-p", "16384", "-n", "0", "-fa", "on",
                        "-ctk", "q4_0", "-ctv", "q4_0", "-ngl", "99", "-r", "1", "-o", "json"],
                       capture_output=True, text=True, timeout=1200, env=env2)
    row = json.loads(r.stdout)[-1]
    out("sparse_disable_bench", commit=row["build_commit"], pp16384_ts=row["avg_ts"], gpu=row["gpu_info"])
except Exception as e:
    out("sparse_disable_bench", error=str(e)[:200])
print("PROGRESS label=server done=3 total=3 value=toggle", flush=True)

# Final cleanliness: no llama processes, VRAM at baseline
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
print("PROGRESS label=server done=3 total=3 value=done", flush=True)
