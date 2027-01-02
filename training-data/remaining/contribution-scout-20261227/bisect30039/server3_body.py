import json, os, subprocess, time, urllib.request, urllib.error

BASE = r"D:\tools\bisect30039"
MODEL = r"D:\models\work\bisect30039\Qwen3.5-9B-Q4_K_M.gguf"
PORT = 18125
TARGET = 10890

def out(kind, **kw):
    print("RESULT " + json.dumps({"kind": kind, **kw}), flush=True)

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
        raw = e.read().decode(errors="replace")
        pn = None
        try:
            pn = json.loads(raw)["error"]["n_prompt_tokens"]
        except Exception:
            pass
        return None, (f"HTTP {e.code}", pn)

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
# 48000 chars measured 16584 tokens; scale to TARGET
n_chars = int(48000 * TARGET / 16584)
prompt = (unit * (n_chars // len(unit) + 1))[:n_chars]
out("prompt_built", chars=len(prompt))

srv = start_server(os.path.join(BASE, "rel-b10455"))
if srv is None:
    out("calibration", error="server failed to start")
else:
    res, err = completion(prompt)
    if err:
        out("calibration", error=err[0], prompt_n_from_error=err[1])
        if err[1]:
            n_chars = int(len(prompt) * (TARGET / err[1]))
            prompt = (unit * (n_chars // len(unit) + 1))[:n_chars]
            out("rescaled_prompt", chars=len(prompt))
            res, err = completion(prompt)
            if res:
                out("calibration2", prompt_n=res["timings"]["prompt_n"])
            else:
                out("calibration2", error=err[0])
    else:
        out("calibration", prompt_n=res["timings"]["prompt_n"])
    stop(srv)
time.sleep(3)

for tag in ["b10455", "b11429"]:
    srv = start_server(os.path.join(BASE, "rel-" + tag))
    if srv is None:
        out("server_run", tag=tag, error="server failed to start")
        continue
    res, err = completion(prompt)
    if err:
        out("server_run", tag=tag, error=err[0], prompt_n_from_error=err[1])
    else:
        t = res["timings"]
        out("server_run", tag=tag, prompt_n=t["prompt_n"],
            prompt_per_second=round(t["prompt_per_second"], 1),
            predicted_per_second=round(t["predicted_per_second"], 1),
            predicted_n=t["predicted_n"])
    stop(srv)
    time.sleep(3)
    print(f"PROGRESS label=server3 done={1 if tag=='b10455' else 2} total=2 value={tag}", flush=True)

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
print("PROGRESS label=server3 done=2 total=2 value=done", flush=True)
