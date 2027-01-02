#!/usr/bin/env python3
"""Build the cache-retry job body: ONE exploratory round of the
moe-cache arm at 4096 MiB (the registered 10064 MiB budget failed
to allocate: single 2.16 GiB Vulkan allocation over the device
limit). Same protocol as leg 2 (warmup, 4096-tok class prompts,
256 gen, temp 0). Output: job_body_cache.py beside this file."""
import base64, hashlib, os, zlib

HERE = os.path.dirname(os.path.abspath(__file__))


def blob(path):
    data = open(path, "rb").read()
    return [hashlib.sha256(data).hexdigest(),
            base64.b64encode(zlib.compress(data, 9)).decode()]


payload = {name: blob(os.path.join(HERE, "corpus", f"class-{name}.txt"))
           for name in ("coding", "prose", "json", "math")}

TEMPLATE = r'''
# ==== Hot-expert leg 2, cache retry (exploratory, off-budget):
# --cpu-moe + --moe-cache-mib 4096, one round, 4 classes.
import base64, ctypes, hashlib, json, os, subprocess, time
import urllib.request, zlib

try:
    _k = ctypes.windll.kernel32
    _k.SetPriorityClass(_k.GetCurrentProcess(), 0x00004000)
except Exception:
    pass

PAYLOAD = %%PAYLOAD%%
BIN_DIR = r"D:\tools\llamacpp-vulkan-current"
SERVER = os.path.join(BIN_DIR, "llama-server.exe")
BENCH = os.path.join(BIN_DIR, "llama-bench.exe")
WORK = r"D:\tools\hot-expert-leg2"
MODEL = (r"D:\models\llm\unsloth\Qwen4-35B-A3B-GGUF"
         r"\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
PORT = 18096
BASE = f"http://127.0.0.1:{PORT}"
CLASSES = ["coding", "prose", "json", "math"]
RESULTS = {"job": "anychip-hot-expert-leg2-cache4096", "cells": [],
           "errors": []}


def result_line(kind, rec):
    print("RESULT " + json.dumps({"kind": kind, **rec},
                                 separators=(",", ":")), flush=True)


def list_devices(pin):
    env = dict(os.environ)
    if pin is not None:
        env["GGML_VK_VISIBLE_DEVICES"] = pin
    r = subprocess.run([BENCH, "--list-devices"], capture_output=True,
                       text=True, timeout=180, cwd=BIN_DIR, env=env)
    return r.stdout + r.stderr


def http_json(path, payload=None, timeout=120):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        BASE + path, data=data,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def wait_health(proc, timeout_s=600):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(BASE + "/health",
                                        timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def main():
    print("ANYCHIP HOT-EXPERT LEG2 - CACHE 4096 RETRY", flush=True)
    listing = list_devices("0")
    assert "RX 9070 XT" in listing and "RX 5700 XT" not in listing
    log_path = os.path.join(WORK, "leg2-cache4096-server.log")
    env = dict(os.environ)
    env["GGML_VK_VISIBLE_DEVICES"] = "0"
    env["HF_HUB_OFFLINE"] = "1"
    args = [SERVER, "-m", MODEL, "-ngl", "99", "-c", "16384",
            "-ctk", "q8_0", "-ctv", "q8_0", "-np", "1",
            "-t", "8", "-tb", "8", "--host", "127.0.0.1",
            "--port", str(PORT),
            "--cpu-moe", "--moe-cache-mib", "4096"]
    t0 = time.time()
    with open(log_path, "wb") as logf:
        proc = subprocess.Popen(args, stdout=logf,
                                stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL,
                                cwd=BIN_DIR, env=env)
        ok = wait_health(proc)
        result_line("loaded", {"arm": "cache4096", "health_ok": ok,
                               "load_wall_s": round(time.time() - t0, 2),
                               "exit": proc.poll()})
        if ok:
            tokens = {}
            warm = None
            for cls in CLASSES:
                sha, b64 = PAYLOAD[cls]
                raw = zlib.decompress(base64.b64decode(b64))
                assert hashlib.sha256(raw).hexdigest() == sha
                toks = http_json(
                    "/tokenize",
                    {"content": raw.decode("utf-8", "replace")},
                    timeout=300)["tokens"]
                tokens[cls] = toks[:4096]
                if cls == "prose":
                    warm = toks[8192:10240]
            http_json("/completion",
                      {"prompt": warm, "n_predict": 128,
                       "temperature": 0.0, "seed": 42,
                       "ignore_eos": True}, timeout=1200)
            for cls in CLASSES:
                r = http_json("/completion",
                              {"prompt": tokens[cls], "n_predict": 256,
                               "temperature": 0.0, "seed": 42,
                               "ignore_eos": True}, timeout=1200)
                tm = r.get("timings", {})
                cell = {"arm": "cache4096", "round": 1, "cls": cls,
                        "prompt_n": tm.get("prompt_n"),
                        "predicted_n": tm.get("predicted_n"),
                        "pp_tps": tm.get("prompt_per_second"),
                        "tg_tps": tm.get("predicted_per_second")}
                RESULTS["cells"].append(cell)
                result_line("cell", cell)
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=30)
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        log = f.read()
    cache_lines = [ln.strip()[-120:] for ln in log.splitlines()
                   if "moe" in ln.lower() or "MoE" in ln][:12]
    result_line("cache_log", {"lines": cache_lines})
    time.sleep(5)
    tl = subprocess.run(["tasklist", "/FI",
                         "IMAGENAME eq llama-server.exe"],
                        capture_output=True, text=True, timeout=30)
    pin0 = list_devices("0")
    vram = [ln.strip() for ln in pin0.splitlines()
            if "Vulkan0:" in ln and "MiB free" in ln]
    result_line("release", {
        "server_running_after": "llama-server.exe" in tl.stdout,
        "vram_pin0_after": vram})
    rpath = os.path.join(WORK, "leg2-cache4096-results.json")
    with open(rpath, "w", encoding="utf-8") as fh:
        json.dump(RESULTS, fh)
    print("RESULTS_FILE_WRITTEN " + rpath, flush=True)
    print("=== ANYCHIP-HOT-EXPERT-LEG2-CACHE4096 DONE (status=done) ===",
          flush=True)


main()
'''

body = TEMPLATE.replace("%%PAYLOAD%%", repr(payload))
out = os.path.join(HERE, "job_body_cache.py")
with open(out, "w", encoding="utf-8") as f:
    f.write(body)
print("wrote", out, len(body), "bytes")
