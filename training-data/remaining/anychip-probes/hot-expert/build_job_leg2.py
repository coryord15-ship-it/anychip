#!/usr/bin/env python3
"""Build the Joe Link job body for hot-expert leg 2 (placement A/B).
Embeds the 4 class corpus files as zlib+base64 blobs with sha256,
so the job is one self-contained submission. Output: job_body_leg2.py
beside this file. Design + bars: RESULTS-LEG2.md (pre-registered)."""
import base64, hashlib, os, zlib

HERE = os.path.dirname(os.path.abspath(__file__))


def blob(path):
    data = open(path, "rb").read()
    return [hashlib.sha256(data).hexdigest(),
            base64.b64encode(zlib.compress(data, 9)).decode()]


payload = {name: blob(os.path.join(HERE, "corpus", f"class-{name}.txt"))
           for name in ("coding", "prose", "json", "math")}

TEMPLATE = r'''
# ==== AnyChip hot-expert leg 2: placement A/B (RESULTS-LEG2.md,
# pre-registered). Arms: stock / pooled-heat / per-class heat /
# moe-cache, 3 rounds, rotated order, medians. Q-tip DOWN throughout
# (test-only loads, each server stopped before the next starts).
import base64, ctypes, hashlib, json, os, re, subprocess, sys, time
import urllib.request, zlib

try:
    _k = ctypes.windll.kernel32
    _k.SetPriorityClass(_k.GetCurrentProcess(), 0x00004000)  # below-normal
except Exception:
    pass

PAYLOAD = %%PAYLOAD%%
BIN_DIR = r"D:\tools\llamacpp-vulkan-current"
SERVER = os.path.join(BIN_DIR, "llama-server.exe")
BENCH = os.path.join(BIN_DIR, "llama-bench.exe")
WORK = r"D:\tools\hot-expert-leg2"
MODEL = (r"D:\models\llm\unsloth\Qwen4-35B-A3B-GGUF"
         r"\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
PORT = 18094
BASE = f"http://127.0.0.1:{PORT}"
CLASSES = ["coding", "prose", "json", "math"]
RESULTS = {"job": "anychip-hot-expert-leg2-ab", "cells": [],
           "loads": [], "errors": []}
STEP = [0]
TOTAL = [22]


def progress(label):
    STEP[0] += 1
    print(f"PROGRESS label=leg2ab done={STEP[0]} total={TOTAL[0]} "
          f"value={label}", flush=True)


def result_line(kind, rec):
    print("RESULT " + json.dumps({"kind": kind, **rec},
                                 separators=(",", ":")), flush=True)


class MemStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("mem_load", ctypes.c_ulong),
                ("total_phys", ctypes.c_ulonglong),
                ("avail_phys", ctypes.c_ulonglong),
                ("total_page", ctypes.c_ulonglong),
                ("avail_page", ctypes.c_ulonglong),
                ("total_virt", ctypes.c_ulonglong),
                ("avail_virt", ctypes.c_ulonglong),
                ("avail_ext", ctypes.c_ulonglong)]


def ram_avail_gb():
    ms = MemStatus()
    ms.length = ctypes.sizeof(MemStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
    return ms.avail_phys / 1e9


def list_devices(pin):
    env = dict(os.environ)
    if pin is not None:
        env["GGML_VK_VISIBLE_DEVICES"] = pin
    r = subprocess.run([BENCH, "--list-devices"], capture_output=True,
                       text=True, timeout=180, cwd=BIN_DIR, env=env)
    return r.stdout + r.stderr


def http_json(path, payload=None, timeout=120):
    data = None
    headers = {"Content-Type": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode()
    req = urllib.request.Request(BASE + path, data=data, headers=headers)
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


def ot_string(layers):
    return ",".join(
        r"blk\.%d\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU" % i
        for i in layers)


SETS = {
    "pooled": [3, 6, 7, 10, 15, 19, 20, 22, 23, 24, 25, 26, 27, 28,
               29, 31, 32, 34, 36, 37],
    "heat-coding": [3, 6, 7, 10, 15, 16, 19, 20, 21, 22, 23, 24, 25,
                    27, 28, 29, 31, 32, 34, 37],
    "heat-prose": [3, 6, 7, 10, 15, 16, 19, 20, 24, 25, 27, 28, 29,
                   30, 31, 32, 33, 34, 36, 37],
    "heat-json": [3, 6, 7, 9, 10, 11, 12, 15, 17, 19, 20, 22, 23, 24,
                  26, 28, 29, 32, 37, 38],
    "heat-math": [3, 5, 6, 8, 9, 10, 11, 12, 13, 15, 17, 20, 21, 22,
                  23, 24, 25, 26, 36, 37],
}
ARMS = {
    "stock": ["--n-cpu-moe", "20"],
    "pooled": ["-ot", ot_string(SETS["pooled"])],
    "heat-coding": ["-ot", ot_string(SETS["heat-coding"])],
    "heat-prose": ["-ot", ot_string(SETS["heat-prose"])],
    "heat-json": ["-ot", ot_string(SETS["heat-json"])],
    "heat-math": ["-ot", ot_string(SETS["heat-math"])],
    "cache": ["--cpu-moe", "--moe-cache-mib", "10064"],
}
ARM_ORDER = ["stock", "pooled", "heat-coding", "heat-prose",
             "heat-json", "heat-math", "cache"]
ARM_CLASSES = {a: CLASSES for a in ("stock", "pooled", "cache")}
for c in CLASSES:
    ARM_CLASSES[f"heat-{c}"] = [c]

TOKENS = {}
WARMUP_TOKENS = [None]


def start_server(arm, rnd):
    rec = {"arm": arm, "round": rnd}
    listing = list_devices("0")
    lines = [ln.strip() for ln in listing.splitlines()
             if ln.strip().startswith("Vulkan")]
    rec["device_listing"] = lines
    if "RX 9070 XT" not in listing or "RX 5700 XT" in listing:
        rec["error"] = "pin0 name assert failed"
        RESULTS["errors"].append(f"{arm} r{rnd}: {rec['error']}")
        result_line("load_error", rec)
        return None, rec
    log_path = os.path.join(WORK, f"leg2-{arm}-r{rnd}-server.log")
    env = dict(os.environ)
    env["GGML_VK_VISIBLE_DEVICES"] = "0"
    env["HF_HUB_OFFLINE"] = "1"
    args = [SERVER, "-m", MODEL, "-ngl", "99", "-c", "16384",
            "-ctk", "q8_0", "-ctv", "q8_0", "-np", "1",
            "-t", "8", "-tb", "8",
            "--host", "127.0.0.1", "--port", str(PORT)] + ARMS[arm]
    rec["cmd"] = " ".join(args)
    rec["log_file"] = log_path
    t0 = time.time()
    logf = open(log_path, "wb")
    proc = subprocess.Popen(args, stdout=logf,
                            stderr=subprocess.STDOUT, cwd=BIN_DIR,
                            env=env)
    ok = wait_health(proc, 600)
    rec["load_wall_s"] = round(time.time() - t0, 2)
    rec["health_ok"] = ok
    if not ok:
        rec["error"] = f"no health; exit={proc.poll()}"
        RESULTS["errors"].append(f"{arm} r{rnd}: {rec['error']}")
        result_line("load_error", rec)
        try:
            proc.kill()
        except Exception:
            pass
        logf.close()
        return None, rec
    rec["_logf"] = logf
    rec["_proc"] = proc
    try:
        after = list_devices("0")
        m = re.search(r"Vulkan0:.*?\((\d+) MiB, (\d+) MiB free\)",
                      after)
        rec["vram_free_mib_after_load"] = int(m.group(2)) if m else None
    except Exception as exc:
        rec["vram_free_mib_after_load"] = f"error: {exc}"
    RESULTS["loads"].append({k: v for k, v in rec.items()
                             if not k.startswith("_")})
    result_line("loaded", {"arm": arm, "round": rnd,
                           "load_wall_s": rec["load_wall_s"],
                           "vram_free_mib_after_load":
                           rec["vram_free_mib_after_load"]})
    return proc, rec


def stop_server(rec):
    proc = rec.get("_proc")
    if proc is None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=30)
        how = "terminate"
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=30)
        how = "kill"
    if rec.get("_logf"):
        rec["_logf"].close()
    result_line("unloaded", {"arm": rec["arm"], "round": rec["round"],
                             "how": how})


def ensure_tokens():
    if TOKENS:
        return
    for cls in CLASSES:
        sha, b64 = PAYLOAD[cls]
        raw = zlib.decompress(base64.b64decode(b64))
        assert hashlib.sha256(raw).hexdigest() == sha, cls
        text = raw.decode("utf-8", "replace")
        toks = http_json("/tokenize", {"content": text},
                         timeout=300)["tokens"]
        TOKENS[cls] = toks[:4096]
        if cls == "prose":
            WARMUP_TOKENS[0] = toks[8192:10240]
        result_line("tokenized", {"cls": cls,
                                  "n_tokens": len(TOKENS[cls])})


def run_cell(arm, rnd, cls):
    r = http_json("/completion",
                  {"prompt": TOKENS[cls], "n_predict": 256,
                   "temperature": 0.0, "seed": 42,
                   "ignore_eos": True},
                  timeout=1200)
    tm = r.get("timings", {})
    cell = {"arm": arm, "round": rnd, "cls": cls,
            "prompt_n": tm.get("prompt_n"),
            "predicted_n": tm.get("predicted_n"),
            "pp_tps": tm.get("prompt_per_second"),
            "tg_tps": tm.get("predicted_per_second")}
    RESULTS["cells"].append(cell)
    result_line("cell", cell)
    return cell


def main():
    os.makedirs(WORK, exist_ok=True)
    print("ANYCHIP HOT-EXPERT LEG2 - PLACEMENT A/B", flush=True)
    RESULTS["ram_avail_gb_before"] = ram_avail_gb()
    devs = list_devices(None)
    RESULTS["devices_before"] = [
        ln.strip() for ln in devs.splitlines()
        if ln.strip().startswith("Vulkan")]
    pin0 = list_devices("0")
    RESULTS["vram_pin0_before"] = [
        ln.strip() for ln in pin0.splitlines()
        if "Vulkan0:" in ln and "MiB free" in ln]
    try:
        r = subprocess.run(["powercfg", "/getactivescheme"],
                           capture_output=True, text=True, timeout=30)
        RESULTS["power_scheme"] = (r.stdout + r.stderr).strip()
    except Exception as exc:
        RESULTS["power_scheme"] = f"error: {exc}"
    tl = subprocess.run(["tasklist", "/FI",
                         "IMAGENAME eq llama-server.exe"],
                        capture_output=True, text=True, timeout=30)
    RESULTS["server_running_before"] = ("llama-server.exe"
                                         in tl.stdout)
    result_line("baseline", {
        "ram_avail_gb": RESULTS["ram_avail_gb_before"],
        "devices": RESULTS["devices_before"],
        "vram_pin0": RESULTS["vram_pin0_before"],
        "server_running_before": RESULTS["server_running_before"]})
    progress("baseline")

    loads_ok = [0]
    for rnd in (1, 2, 3):
        shift = (rnd - 1) * 2 % len(ARM_ORDER)
        order = ARM_ORDER[shift:] + ARM_ORDER[:shift]
        for arm in order:
            proc, rec = start_server(arm, rnd)
            if proc is None:
                continue
            loads_ok[0] += 1
            try:
                ensure_tokens()
                http_json("/completion",
                          {"prompt": WARMUP_TOKENS[0],
                           "n_predict": 128, "temperature": 0.0,
                           "seed": 42, "ignore_eos": True},
                          timeout=1200)
                for cls in ARM_CLASSES[arm]:
                    run_cell(arm, rnd, cls)
            except Exception as exc:
                RESULTS["errors"].append(
                    f"{arm} r{rnd}: {type(exc).__name__}: {exc}")
                result_line("arm_error", {"arm": arm, "round": rnd,
                                          "error": str(exc)})
            stop_server(rec)
            progress(f"r{rnd}-{arm}")
            time.sleep(3)
        if rnd == 1 and loads_ok[0] == 0:
            RESULTS["errors"].append(
                "FATAL: zero successful loads in round 1 - aborting")
            result_line("fatal", {"reason": "zero loads in round 1"})
            break

    time.sleep(5)
    RESULTS["ram_avail_gb_after"] = ram_avail_gb()
    pin0 = list_devices("0")
    RESULTS["vram_pin0_after"] = [
        ln.strip() for ln in pin0.splitlines()
        if "Vulkan0:" in ln and "MiB free" in ln]
    tl = subprocess.run(["tasklist", "/FI",
                         "IMAGENAME eq llama-server.exe"],
                        capture_output=True, text=True, timeout=30)
    RESULTS["server_running_after"] = ("llama-server.exe"
                                        in tl.stdout)
    result_line("release", {
        "ram_avail_gb_after": RESULTS["ram_avail_gb_after"],
        "vram_pin0_after": RESULTS["vram_pin0_after"],
        "server_running_after": RESULTS["server_running_after"]})
    progress("release-checked")
    finish()


def finish():
    try:
        rpath = os.path.join(WORK, "leg2-results.json")
        with open(rpath, "w", encoding="utf-8") as fh:
            json.dump(RESULTS, fh)
        print("RESULTS_FILE_WRITTEN " + rpath, flush=True)
    except Exception as exc:
        print(f"RESULTS_FILE_WRITE_FAILED: {exc}", flush=True)
    print("=== ANYCHIP-HOT-EXPERT-LEG2-AB DONE (status=done) ===",
          flush=True)


main()
'''

body = TEMPLATE.replace("%%PAYLOAD%%", repr(payload))
out = os.path.join(HERE, "job_body_leg2.py")
with open(out, "w", encoding="utf-8") as f:
    f.write(body)
print("wrote", out, len(body), "bytes")
