# ==== Apply the leg-2 winning heat layout to Q-tip's standing launch config.
# Recon (jobs hot-expert-find-qtip-config{,2,3,4}) established: there is NO
# pre-existing launcher script/config file for Q-tip on the Windows side -
# every normal load uses the canonical D-fast line recorded in the harness
# files (phase_split_main.py / job_body_leg2.py):
#   llama-server -m <UD-Q4_K_M> -ngl 99 -c 16384 -ctk q8_0 -ctv q8_0
#                -np 1 -t 8 -tb 8 --n-cpu-moe 20     (pin 0, 9070 XT)
# This job materializes that standing config as D:\tools\qtip-launch.bat
# with ONLY the expert-placement part changed: --n-cpu-moe 20 replaced by
# the leg-2 benchmarked --override-tensor string (CPU layers
# {3,6,7,10,15,19,20,22,23,24,25,26,27,28,29,31,32,34,36,37}), writes the
# previous layout as the beside-it backup, then smoke-verifies the NEW
# config with one bounded load and unloads. Q-tip ends DOWN.
import ctypes, json, os, re, subprocess, time, urllib.request

try:
    _k = ctypes.windll.kernel32
    _k.SetPriorityClass(_k.GetCurrentProcess(), 0x00004000)  # below-normal
except Exception:
    pass

BIN_DIR = r"D:\tools\llamacpp-vulkan-current"
SERVER = os.path.join(BIN_DIR, "llama-server.exe")
BENCH = os.path.join(BIN_DIR, "llama-bench.exe")
MODEL = (r"D:\models\llm\unsloth\Qwen4-35B-A3B-GGUF"
         r"\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
WORK = r"D:\tools\hot-expert-leg2"
CFG = r"D:\tools\qtip-launch.bat"
BAK = r"D:\tools\qtip-launch-ncpumoe20.bat.bak"
PORT = 18093
BASE = f"http://127.0.0.1:{PORT}"
CPU_LAYERS = [3, 6, 7, 10, 15, 19, 20, 22, 23, 24, 25, 26, 27, 28, 29,
              31, 32, 34, 36, 37]
OVERRIDE = ",".join(
    rf"blk\.{i}\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU" for i in CPU_LAYERS)
RESULTS = {"job": "hot-expert-apply-heat-layout", "errors": []}
STEP = [0]
TOTAL = [7]


def progress(label):
    STEP[0] += 1
    print(f"PROGRESS label=apply done={STEP[0]} total={TOTAL[0]} "
          f"value={label}", flush=True)


def result_line(kind, rec):
    print("RESULT " + json.dumps({"kind": kind, **rec},
                                 separators=(",", ":")), flush=True)


def list_devices():
    env = dict(os.environ)
    env["GGML_VK_VISIBLE_DEVICES"] = "0"
    r = subprocess.run([BENCH, "--list-devices"], capture_output=True,
                       text=True, timeout=180, cwd=BIN_DIR, env=env)
    return r.stdout + r.stderr


def vram_free_9070():
    m = re.search(r"Vulkan0:.*?\(\d+ MiB, (\d+) MiB free\)", list_devices())
    return int(m.group(1)) if m else None


def llama_procs():
    r = subprocess.run(["tasklist", "/FI", "IMAGENAME eq llama-server.exe",
                        "/NH"], capture_output=True, text=True, timeout=60)
    return "llama-server.exe" in r.stdout


def http_json(path, payload=None, timeout=120):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(BASE + path, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def wait_health(proc, timeout_s=600):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def bat_text(placement_args, header_note):
    lines = [
        "@echo off",
        "rem ============================================================",
        "rem Q-tip standing launch config (Windows / Vulkan lane).",
        "rem " + header_note,
        "rem Canonical base line (D-fast champion, harness records:",
        "rem phase_split_main.py / hot-expert job_body_leg2.py):",
        "rem   model Qwen4-35B-A3B UD-Q4_K_M, -ngl 99, -c 16384,",
        "rem   KV q8_0, -np 1, -t 8 -tb 8, pin 0 = RX 9070 XT.",
        "rem Env: GGML_VK_VISIBLE_DEVICES=0 (name-asserted 9070 XT),",
        "rem HF_HUB_OFFLINE=1, TENSILE_AUTO_GSU_ALGO=1 (zinc hipBLASLt",
        "rem corruption guard - standing Q-tip launch env, keep set).",
        "rem ============================================================",
        "set GGML_VK_VISIBLE_DEVICES=0",
        "set HF_HUB_OFFLINE=1",
        "set TENSILE_AUTO_GSU_ALGO=1",
        (r'"D:\tools\llamacpp-vulkan-current\llama-server.exe"'
         r' -m "D:\models\llm\unsloth\Qwen4-35B-A3B-GGUF'
         r'\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"'
         " -ngl 99 -c 16384 -ctk q8_0 -ctv q8_0 -np 1 -t 8 -tb 8"
         " --host 127.0.0.1 --port 8080 " + placement_args),
        "",
    ]
    return "\r\n".join(lines)


def main():
    os.makedirs(WORK, exist_ok=True)
    # ---- baseline ------------------------------------------------------
    progress("baseline")
    listing = list_devices()
    RESULTS["device_listing"] = [ln.strip() for ln in listing.splitlines()
                                  if "Vulkan" in ln and "=" in ln]
    if "RX 9070 XT" not in listing:
        RESULTS["errors"].append("pin0 is not the RX 9070 XT")
        result_line("baseline", RESULTS)
        return
    RESULTS["vram_free_before"] = vram_free_9070()
    RESULTS["llama_running_before"] = llama_procs()
    if RESULTS["llama_running_before"]:
        RESULTS["errors"].append("llama-server already running at baseline")
        result_line("baseline", RESULTS)
        return
    result_line("baseline", {"vram_free_before": RESULTS["vram_free_before"],
                             "device_listing": RESULTS["device_listing"]})

    # ---- write backup (previous layout) + new config -------------------
    progress("write-configs")
    bak_text = bat_text("--n-cpu-moe 20",
                        "BACKUP of the previous layout (--n-cpu-moe 20). "
                        "Restore: copy this file over qtip-launch.bat.")
    new_text = bat_text(f'--override-tensor "{OVERRIDE}"',
                        "Expert placement: leg-2 winning heat layout "
                        "(override-tensor, CPU layers "
                        "3,6,7,10,15,19,20,22,23,24,25,26,27,28,29,31,32,"
                        "34,36,37) - applied Dec 27, 2026 on Cory's order. "
                        "Previous layout backed up beside this file as "
                        "qtip-launch-ncpumoe20.bat.bak.")
    with open(BAK, "w", newline="") as f:
        f.write(bak_text)
    with open(CFG, "w", newline="") as f:
        f.write(new_text)
    RESULTS["config_file"] = CFG
    RESULTS["backup_file"] = BAK
    RESULTS["config_bytes"] = os.path.getsize(CFG)
    RESULTS["backup_bytes"] = os.path.getsize(BAK)
    # read back and verify content
    back = open(CFG).read()
    RESULTS["config_has_override"] = ("--override-tensor" in back
                                      and "n-cpu-moe" not in back)
    RESULTS["config_has_tensile"] = "TENSILE_AUTO_GSU_ALGO=1" in back
    backb = open(BAK).read()
    RESULTS["backup_has_ncpumoe20"] = "--n-cpu-moe 20" in backb
    result_line("configs_written",
                {k: RESULTS[k] for k in
                 ("config_file", "backup_file", "config_bytes", "backup_bytes",
                  "config_has_override", "config_has_tensile",
                  "backup_has_ncpumoe20")})

    # ---- smoke load with the NEW config's exact args --------------------
    progress("smoke-load")
    env = dict(os.environ)
    env["GGML_VK_VISIBLE_DEVICES"] = "0"
    env["HF_HUB_OFFLINE"] = "1"
    env["TENSILE_AUTO_GSU_ALGO"] = "1"
    args = [SERVER, "-m", MODEL, "-ngl", "99", "-c", "16384",
            "-ctk", "q8_0", "-ctv", "q8_0", "-np", "1",
            "-t", "8", "-tb", "8",
            "--host", "127.0.0.1", "--port", str(PORT),
            "--override-tensor", OVERRIDE, "-v"]
    log_path = os.path.join(WORK, "apply-smoke-server.log")
    logf = open(log_path, "wb")
    t0 = time.time()
    proc = subprocess.Popen(args, stdout=logf, stderr=subprocess.STDOUT,
                            cwd=BIN_DIR, env=env)
    ok = wait_health(proc, 600)
    RESULTS["smoke_health_ok"] = ok
    RESULTS["smoke_load_wall_s"] = round(time.time() - t0, 2)
    RESULTS["smoke_log"] = log_path
    if not ok:
        RESULTS["errors"].append(f"smoke server no health; exit={proc.poll()}")
        try:
            proc.kill()
        except Exception:
            pass
        logf.close()
        result_line("smoke_failed", RESULTS)
        return
    result_line("smoke_loaded", {"load_wall_s": RESULTS["smoke_load_wall_s"]})

    # ---- one short generation ------------------------------------------
    progress("smoke-generation")
    gen = http_json("/completion",
                    {"prompt": "The capital of France is", "n_predict": 64,
                     "temperature": 0.0, "seed": 42}, timeout=300)
    RESULTS["smoke_text"] = gen.get("content", "")
    RESULTS["smoke_timings"] = gen.get("timings", {})
    result_line("smoke_generation",
                {"text": RESULTS["smoke_text"][:200],
                 "predicted_per_second":
                 RESULTS["smoke_timings"].get("predicted_per_second")})

    # ---- unload ---------------------------------------------------------
    progress("unload")
    proc.terminate()
    try:
        proc.wait(timeout=30)
        how = "terminate"
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=30)
        how = "kill"
    logf.close()
    RESULTS["unload_how"] = how
    time.sleep(3)

    # ---- verify overrides landed on the designed layers -----------------
    progress("verify-overrides")
    log = open(log_path, errors="ignore").read()
    # Proven leg-2 probe method: loader verbose lines containing
    # "overridden" name the tensor (blk.<i>.ffn_*_exps) and its buffer.
    ovr_lines = [ln for ln in log.splitlines() if "overridden" in ln]
    overridden = set()
    for ln in ovr_lines:
        m = re.search(r"blk\.(\d+)\.ffn_(?:up|down|gate|gate_up)_(?:ch)?exps",
                      ln)
        if m and "CPU" in ln:
            overridden.add(int(m.group(1)))
    RESULTS["override_layers_seen"] = sorted(overridden)
    RESULTS["override_layers_match"] = (sorted(overridden) == CPU_LAYERS)
    RESULTS["override_log_lines"] = len(ovr_lines)
    RESULTS["override_sample"] = ovr_lines[0].strip()[-160:] if ovr_lines else None
    result_line("overrides", {"layers_seen": RESULTS["override_layers_seen"],
                              "match": RESULTS["override_layers_match"],
                              "log_lines": RESULTS["override_log_lines"],
                              "sample": RESULTS["override_sample"]})

    # ---- release check ---------------------------------------------------
    progress("release-check")
    RESULTS["vram_free_after"] = vram_free_9070()
    RESULTS["llama_running_after"] = llama_procs()
    RESULTS["baseline_restored"] = (
        RESULTS["vram_free_after"] == RESULTS["vram_free_before"]
        and not RESULTS["llama_running_after"])
    result_line("release", {"vram_free_after": RESULTS["vram_free_after"],
                            "llama_running_after":
                            RESULTS["llama_running_after"],
                            "baseline_restored": RESULTS["baseline_restored"]})
    print("RESULTS_JSON " + json.dumps(RESULTS), flush=True)


main()
