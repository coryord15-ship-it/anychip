# ==== AnyChip card 14: resident-weight split serving test.
# Qwen4-35B-A3B UD-Q4_K_M (2 shards, 35.18 GB on disk) via the
# standalone llama.cpp Vulkan build b13721 (official ggml-org release,
# downloaded Dec 26 with Cory's approval) at D:\tools\llamacpp-vulkan-current
# (the repo lane's backend; NOT LM Studio). Context 16384, KV q8_0,
# -ngl 99, champion preferences otherwise. Configs:
#   S  single 9070 XT, --n-cpu-moe 20 (champion, in-session baseline)
#   R  split 9070+5700 resident, --tensor-split 2,1, --n-cpu-moe 20
#   R0 split, --n-cpu-moe 0 (pure-GPU residency attempt; may not fit)
# Per config: device name-assert under the pin, server load, fixed
# temp-0 prompts (coherence), a ~12k-token deep-context generation,
# timings from the server itself. After all configs: processes dead,
# VRAM free (llama-bench --list-devices) and system RAM compared to
# the pre-test baseline. Q-tip's default state is DOWN - this load
# is test-only and everything is unloaded at the end.
import ctypes
import json
import os
import subprocess
import time
import urllib.request

BIN_DIR = r"D:\tools\llamacpp-vulkan-current"
SERVER = os.path.join(BIN_DIR, "llama-server.exe")
BENCH = os.path.join(BIN_DIR, "llama-bench.exe")
MODEL = (r"D:\models\llm\unsloth\Qwen4-35B-A3B-GGUF"
         r"\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
PORT = 18091
BASE = f"http://127.0.0.1:{PORT}"
RESULTS = {"job": "anychip-resident-split-qwen4", "configs": [],
           "errors": []}
STEP = [0]
TOTAL = [16]


def progress(label):
    STEP[0] += 1
    print(f"PROGRESS label=residentsplit done={STEP[0]} "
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
                                        timeout=5) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(3)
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


def run_config(name, pin, extra_args, expect_names):
    rec = {"config": name, "pin": pin, "extra_args": extra_args}
    listing = list_devices(pin)
    rec["device_listing"] = [ln.strip() for ln in listing.splitlines()
                             if "Vulkan" in ln and "=" in ln]
    missing = [n for n in expect_names if n not in listing]
    if missing:
        rec["error"] = f"name assert failed, missing {missing}"
        RESULTS["errors"].append(f"{name}: {rec['error']}")
        result_line("config_error", rec)
        return rec
    progress(f"{name}-assert-ok")
    log_path = os.path.join(os.getcwd(),
                            f"resident-{name}-server.log")
    env = dict(os.environ)
    env["GGML_VK_VISIBLE_DEVICES"] = pin
    env["HF_HUB_OFFLINE"] = "1"
    args = [SERVER, "-m", MODEL, "-ngl", "99", "-c", "16384",
            "-ctk", "q8_0", "-ctv", "q8_0", "-np", "1",
            "--host", "127.0.0.1", "--port", str(PORT)] + extra_args
    rec["cmd"] = " ".join(args)
    t_start = time.time()
    with open(log_path, "wb") as logf:
        proc = subprocess.Popen(args, stdout=logf,
                                stderr=subprocess.STDOUT, cwd=BIN_DIR,
                                env=env)
        try:
            ok = wait_health(proc, 600)
            rec["load_wall_s"] = time.time() - t_start
            rec["health_ok"] = ok
            if not ok:
                rec["error"] = ("server did not reach health; "
                                f"exit={proc.poll()}")
                RESULTS["errors"].append(f"{name}: {rec['error']}")
                result_line("config_error", rec)
                return rec
            progress(f"{name}-loaded")
            gens = []
            for p in PROMPTS:
                r = http_json("/completion", p, timeout=600)
                gens.append({
                    "prompt": p["prompt"],
                    "text": r.get("content", ""),
                    "timings": r.get("timings", {})})
                result_line("gen", {"config": name,
                                    "prompt": p["prompt"][:30],
                                    "tg": r.get("timings", {}).get(
                                        "predicted_per_second"),
                                    "text": r.get("content",
                                                  "")[:200]})
            rec["generations"] = gens
            # deep-context leg: ~12k tokens of prompt, then generate
            toks = http_json("/tokenize", {"content": PARA * 400},
                             timeout=120)["tokens"]
            deep = toks[:12000]
            r = http_json("/completion",
                          {"prompt": deep, "n_predict": 128,
                           "temperature": 0.0, "seed": 42},
                          timeout=1200)
            rec["deep_context"] = {
                "prompt_tokens": len(deep),
                "timings": r.get("timings", {}),
                "text": r.get("content", "")[:400]}
            result_line("deep", {"config": name,
                                 "prompt_tokens": len(deep),
                                 "pp_tps": r.get("timings", {}).get(
                                     "prompt_per_second"),
                                 "tg_tps": r.get("timings", {}).get(
                                     "predicted_per_second")})
            progress(f"{name}-gens-done")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=30)
            rec["server_exit"] = proc.poll()
    rec["log_file"] = log_path
    time.sleep(5)
    RESULTS["configs"].append(rec)
    result_line("config_done", {"config": name,
                                "health_ok": rec.get("health_ok"),
                                "exit": rec.get("server_exit")})
    progress(f"{name}-down")
    return rec


def main():
    print("ANYCHIP CARD 14 - RESIDENT-WEIGHT SPLIT SERVING TEST",
          flush=True)
    RESULTS["ram_avail_gb_before"] = ram_avail_gb()
    RESULTS["devices_before"] = [
        ln.strip() for ln in list_devices(None).splitlines()
        if ln.strip().startswith("Vulkan")]
    result_line("baseline", {"ram_avail_gb":
                             RESULTS["ram_avail_gb_before"],
                             "devices": RESULTS["devices_before"]})
    progress("baseline")
    run_config("S_single_9070", "0", ["--n-cpu-moe", "20"],
               ["RX 9070 XT"])
    run_config("R_split_9070_5700", "0,2",
               ["--tensor-split", "2,1", "--n-cpu-moe", "20"],
               ["RX 9070 XT", "RX 5700 XT"])
    run_config("R0_split_no_cpu_moe", "0,2",
               ["--tensor-split", "2,1", "--n-cpu-moe", "0"],
               ["RX 9070 XT", "RX 5700 XT"])
    time.sleep(5)
    RESULTS["ram_avail_gb_after"] = ram_avail_gb()
    RESULTS["devices_after"] = [
        ln.strip() for ln in list_devices(None).splitlines()
        if ln.strip().startswith("Vulkan")]
    result_line("release", {"ram_avail_gb_after":
                            RESULTS["ram_avail_gb_after"],
                            "devices_after": RESULTS["devices_after"]})
    progress("release-checked")
    try:
        agent_dir = os.path.dirname(os.path.dirname(os.getcwd()))
        rpath = os.path.join(agent_dir,
                             "anychip-results-resident-split.json")
        with open(rpath, "w", encoding="utf-8") as fh:
            json.dump(RESULTS, fh)
        print("RESULTS_FILE_WRITTEN " + rpath, flush=True)
    except Exception as exc:
        print(f"RESULTS_FILE_WRITE_FAILED: {type(exc).__name__}: {exc}",
              flush=True)
    print("=== ANYCHIP-RESIDENT-SPLIT-QWEN4 DONE (status=done) ===",
          flush=True)


main()
