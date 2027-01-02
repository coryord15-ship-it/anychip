# ==== AnyChip T13: phase-split placement test.
# Same rig and configs as card 14 (official llama.cpp b13721 Vulkan
# build at D:\tools\llamacpp-vulkan-current, Qwen4-35B-A3B UD-Q4_K_M,
# 16k ctx, KV q8_0, temp 0):
#   D-fast = single 9070 XT (pin 0), --n-cpu-moe 20  (decode champion)
#   P-fast = split 9070+5700 (pin 0,2, tensor-split 2,1),
#            --n-cpu-moe 0                            (prefill champion)
# Legs: baseline (devices/RAM/5700 fix-set state) -> D-fast anchor
# (coherence + 12k-prompt/512-gen deep leg) -> SWITCH D->P timed
# (unload + load) -> P-fast anchor (same legs) -> SWITCH P->D timed ->
# D-fast reload sanity deep leg -> release check (VRAM/RAM vs
# baseline, no llama-server process left). Q-tip's default state is
# DOWN - this load is test-only and everything unloads at the end.
import ctypes
import json
import os
import re
import subprocess
import time
import urllib.request

BIN_DIR = r"D:\tools\llamacpp-vulkan-current"
SERVER = os.path.join(BIN_DIR, "llama-server.exe")
BENCH = os.path.join(BIN_DIR, "llama-bench.exe")
MODEL = (r"D:\models\llm\unsloth\Qwen4-35B-A3B-GGUF"
         r"\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
PORT = 18093
BASE = f"http://127.0.0.1:{PORT}"
RESULTS = {"job": "anychip-phase-split-qwen4", "legs": [],
           "switches": [], "errors": []}
STEP = [0]
TOTAL = [10]


def progress(label):
    STEP[0] += 1
    print(f"PROGRESS label=phasesplit done={STEP[0]} "
          f"total={TOTAL[0]} value={label}", flush=True)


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
    return (r.stdout + r.stderr)


def http_json(path, payload=None, timeout=120):
    data = None
    headers = {"Content-Type": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode()
    req = urllib.request.Request(BASE + path, data=data,
                                 headers=headers)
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


PROMPTS = [
    {"prompt": "The capital of France is", "n_predict": 64,
     "temperature": 0.0, "seed": 42},
    {"prompt": "Write a one-sentence summary of why the sky is blue.",
     "n_predict": 96, "temperature": 0.0, "seed": 42},
]
PARA = ("The harbor town woke before the sun. Fishing boats knocked "
        "against the pier, gulls argued over the night's leavings, "
        "and the lighthouse keeper climbed the iron stairs to put "
        "out the lamp. In the market square, bakers slid the first "
        "trays of bread into stone ovens while the ferryman counted "
        "his coins and watched the fog thin over the water. ")
DEEP_TOKENS = [None]


def fixset_state():
    rec = {}
    try:
        r = subprocess.run(["powercfg", "/getactivescheme"],
                           capture_output=True, text=True, timeout=30)
        rec["scheme_raw"] = (r.stdout + r.stderr).strip()
        rec["high_performance"] = ("8c5e7fda" in
                                   rec["scheme_raw"].lower())
    except Exception as exc:
        rec["scheme_error"] = f"{type(exc).__name__}: {exc}"
    try:
        r = subprocess.run(["powercfg", "/query", "SCHEME_CURRENT",
                            "SUB_PCIEXPRESS", "ASPM"],
                           capture_output=True, text=True, timeout=30)
        out = r.stdout + r.stderr
        rec["aspm_raw_tail"] = out.strip()[-400:]
        m = re.search(r"Current AC Power Setting Index:\s*0x([0-9a-fA-F]+)",
                      out)
        rec["aspm_ac_index"] = int(m.group(1), 16) if m else None
        rec["aspm_off"] = (rec["aspm_ac_index"] == 0)
    except Exception as exc:
        rec["aspm_error"] = f"{type(exc).__name__}: {exc}"
    return rec


def start_server(name, pin, extra_args, expect_names):
    """Start a server, time the load wall. Returns (proc, rec)."""
    rec = {"config": name, "pin": pin, "extra_args": extra_args}
    listing = list_devices(pin)
    rec["device_listing"] = [ln.strip() for ln in listing.splitlines()
                             if "Vulkan" in ln and "=" in ln]
    missing = [n for n in expect_names if n not in listing]
    if missing:
        rec["error"] = f"name assert failed, missing {missing}"
        RESULTS["errors"].append(f"{name}: {rec['error']}")
        result_line("config_error", rec)
        return None, rec
    log_path = os.path.join(os.getcwd(),
                            f"phasesplit-{name}-server.log")
    env = dict(os.environ)
    env["GGML_VK_VISIBLE_DEVICES"] = pin
    env["HF_HUB_OFFLINE"] = "1"
    args = [SERVER, "-m", MODEL, "-ngl", "99", "-c", "16384",
            "-ctk", "q8_0", "-ctv", "q8_0", "-np", "1",
            "--host", "127.0.0.1", "--port", str(PORT)] + extra_args
    rec["cmd"] = " ".join(args)
    rec["log_file"] = log_path
    t_start = time.time()
    logf = open(log_path, "wb")
    proc = subprocess.Popen(args, stdout=logf,
                            stderr=subprocess.STDOUT, cwd=BIN_DIR,
                            env=env)
    ok = wait_health(proc, 600)
    rec["load_wall_s"] = round(time.time() - t_start, 2)
    rec["health_ok"] = ok
    if not ok:
        rec["error"] = f"server did not reach health; exit={proc.poll()}"
        RESULTS["errors"].append(f"{name}: {rec['error']}")
        result_line("config_error", rec)
        try:
            proc.kill()
        except Exception:
            pass
        logf.close()
        return None, rec
    rec["_logf"] = logf
    result_line("loaded", {"config": name,
                           "load_wall_s": rec["load_wall_s"]})
    return proc, rec


def stop_server(proc, rec):
    """Terminate a server; time the unload wall (terminate -> exit)."""
    t0 = time.time()
    proc.terminate()
    try:
        proc.wait(timeout=30)
        how = "terminate"
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=30)
        how = "kill"
    rec["unload_wall_s"] = round(time.time() - t0, 2)
    rec["unload_how"] = how
    rec["server_exit"] = proc.poll()
    if rec.get("_logf"):
        rec["_logf"].close()
        del rec["_logf"]
    result_line("unloaded", {"config": rec["config"],
                             "unload_wall_s": rec["unload_wall_s"],
                             "how": how})
    return rec["unload_wall_s"]


def run_legs(rec, with_shorts=True):
    name = rec["config"]
    if with_shorts:
        gens = []
        for p in PROMPTS:
            r = http_json("/completion", p, timeout=600)
            gens.append({"prompt": p["prompt"],
                         "text": r.get("content", ""),
                         "timings": r.get("timings", {})})
            result_line("gen", {"config": name,
                                "prompt": p["prompt"][:30],
                                "tg": r.get("timings", {}).get(
                                    "predicted_per_second"),
                                "text": r.get("content", "")[:200]})
        rec["generations"] = gens
    if DEEP_TOKENS[0] is None:
        toks = http_json("/tokenize", {"content": PARA * 400},
                         timeout=120)["tokens"]
        DEEP_TOKENS[0] = toks[:12000]
    deep = DEEP_TOKENS[0]
    t0 = time.time()
    r = http_json("/completion",
                  {"prompt": deep, "n_predict": 512,
                   "temperature": 0.0, "seed": 42},
                  timeout=1200)
    wall = round(time.time() - t0, 2)
    tm = r.get("timings", {})
    rec["deep_context"] = {
        "prompt_tokens": len(deep),
        "gen_tokens": tm.get("predicted_n"),
        "client_wall_s": wall,
        "prompt_ms": tm.get("prompt_ms"),
        "prompt_per_second": tm.get("prompt_per_second"),
        "predicted_ms": tm.get("predicted_ms"),
        "predicted_per_second": tm.get("predicted_per_second"),
        "text": r.get("content", "")[:400]}
    result_line("deep", {"config": name,
                         "prompt_tokens": len(deep),
                         "gen_tokens": tm.get("predicted_n"),
                         "client_wall_s": wall,
                         "pp_tps": tm.get("prompt_per_second"),
                         "tg_tps": tm.get("predicted_per_second")})
    RESULTS["legs"].append(rec)
    return rec


def switch(frm_proc, frm_rec, to_name, to_pin, to_args, to_expect, tag):
    """Timed switch: terminate A -> start B -> health. Records the
    full wall (unload + load) plus the parts."""
    t0 = time.time()
    unload = stop_server(frm_proc, frm_rec)
    proc, rec = start_server(to_name, to_pin, to_args, to_expect)
    wall = round(time.time() - t0, 2)
    sw = {"tag": tag, "from": frm_rec["config"], "to": to_name,
          "unload_wall_s": unload,
          "load_wall_s": rec.get("load_wall_s"),
          "switch_wall_s": wall,
          "health_ok": rec.get("health_ok")}
    RESULTS["switches"].append(sw)
    result_line("switch", sw)
    progress(tag)
    return proc, rec


def main():
    print("ANYCHIP T13 - PHASE-SPLIT PLACEMENT TEST", flush=True)
    RESULTS["ram_avail_gb_before"] = ram_avail_gb()
    RESULTS["devices_before"] = [
        ln.strip() for ln in list_devices(None).splitlines()
        if ln.strip().startswith("Vulkan")]
    RESULTS["fixset"] = fixset_state()
    result_line("baseline", {"ram_avail_gb":
                             RESULTS["ram_avail_gb_before"],
                             "devices": RESULTS["devices_before"],
                             "fixset": RESULTS["fixset"]})
    progress("baseline")

    d_args = ["--n-cpu-moe", "20"]
    p_args = ["--tensor-split", "2,1", "--n-cpu-moe", "0"]

    proc, d = start_server("D_fast_single_9070", "0", d_args,
                           ["RX 9070 XT"])
    if proc is None:
        finish()
        return
    progress("D-loaded")
    run_legs(d)
    progress("D-deep-done")

    proc, p = switch(proc, d, "P_fast_split_no_cpu_moe", "0,2", p_args,
                     ["RX 9070 XT", "RX 5700 XT"], "switch-D-to-P")
    if proc is None:
        finish()
        return
    progress("P-loaded")
    run_legs(p)
    progress("P-deep-done")

    proc, d2 = switch(proc, p, "D2_fast_reload", "0", d_args,
                      ["RX 9070 XT"], "switch-P-to-D")
    if proc is None:
        finish()
        return
    progress("D2-loaded")
    run_legs(d2, with_shorts=True)
    progress("D2-deep-done")
    stop_server(proc, d2)

    time.sleep(5)
    RESULTS["ram_avail_gb_after"] = ram_avail_gb()
    RESULTS["devices_after"] = [
        ln.strip() for ln in list_devices(None).splitlines()
        if ln.strip().startswith("Vulkan")]
    tl = subprocess.run(["tasklist", "/FI",
                         "IMAGENAME eq llama-server.exe"],
                        capture_output=True, text=True, timeout=30)
    RESULTS["llama_server_processes_left"] = (
        "llama-server.exe" in tl.stdout)
    result_line("release", {"ram_avail_gb_after":
                            RESULTS["ram_avail_gb_after"],
                            "devices_after": RESULTS["devices_after"],
                            "server_left":
                            RESULTS["llama_server_processes_left"]})
    progress("release-checked")
    finish()


def finish():
    try:
        agent_dir = os.path.dirname(os.path.dirname(os.getcwd()))
        rpath = os.path.join(agent_dir,
                             "anychip-results-phase-split.json")
        with open(rpath, "w", encoding="utf-8") as fh:
            json.dump(RESULTS, fh)
        print("RESULTS_FILE_WRITTEN " + rpath, flush=True)
    except Exception as exc:
        print(f"RESULTS_FILE_WRITE_FAILED: {type(exc).__name__}: {exc}",
              flush=True)
    print("=== ANYCHIP-PHASE-SPLIT-QWEN4 DONE (status=done) ===",
          flush=True)


main()
