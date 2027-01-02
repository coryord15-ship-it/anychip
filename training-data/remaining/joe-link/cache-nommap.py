# cache-nommap.py - Bob #24 (prompt-cache reuse) + #26 (no-mmap A/B)
# Runs on Cory's PC via Joe Link. Engine: official Vulkan b12843.
# Subject: UD-Q3_K_XL. Server/bench-reported timings only (wall times
# are recorded as secondary and labelled as such).
import json, os, random, re, subprocess, sys, time
import urllib.request, urllib.error

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BIN = r"D:\YourProject\moe-arm2\vulkan-official\b12843"
BENCH = os.path.join(BIN, "llama-bench.exe")
SERVER = os.path.join(BIN, "llama-server.exe")
CLI = os.path.join(BIN, "llama-cli.exe")
MODEL = (r"~\.lmstudio\models\unsloth"
         r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
         r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
PORT = 18099
BASE = f"http://127.0.0.1:{PORT}"
TMP = os.environ.get("TEMP", r"C:\Windows\Temp")
SRVLOG = os.path.join(TMP, "cache-nommap-server.log")

RESULTS = {"item24": {}, "item26": {}, "gates": []}


def log(*a):
    print(*a, flush=True)


def ps(cmd, timeout=120):
    r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                       capture_output=True, text=True, timeout=timeout)
    return r.stdout


def gpu_mem():
    out = ps("$d=(Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage')"
             ".CounterSamples|Measure-Object -Property CookedValue -Sum;"
             "$s=(Get-Counter '\\GPU Adapter Memory(*)\\Shared Usage')"
             ".CounterSamples|Measure-Object -Property CookedValue -Sum;"
             "Write-Output ([math]::Round($d.Sum/1MB,1));"
             "Write-Output ([math]::Round($s.Sum/1MB,1))")
    lines = [x.strip() for x in out.strip().splitlines() if x.strip()]
    return float(lines[0]), float(lines[1])


def free_ram_gb():
    out = ps("$o=Get-CimInstance Win32_OperatingSystem;"
             "Write-Output ([math]::Round($o.FreePhysicalMemory/1MB,2))")
    return float(out.strip().splitlines()[-1])


def llama_procs():
    out = subprocess.run(["tasklist"], capture_output=True, text=True,
                         timeout=60).stdout.lower()
    return [n for n in ("llama-bench.exe", "llama-server.exe",
                        "llama-cli.exe") if n in out]


def gate(tag):
    """PASS: RAM>8GB free, shared<400MB, dedicated<2500MB, no llama procs.
    Same thresholds as the accepted knob-sweep gate (LM Studio running
    empty satisfies dedicated<2500MB)."""
    try:
        ram = free_ram_gb()
        ded, shr = gpu_mem()
        procs = llama_procs()
    except Exception as e:
        log(f"GATE {tag}: ERROR {e}")
        return False, {}
    ok = ram > 8.0 and shr < 400 and ded < 2500 and not procs
    info = {"ram_free_gb": ram, "ded_mb": ded, "shr_mb": shr,
            "llama_procs": procs}
    RESULTS["gates"].append({"tag": tag, "pass": ok, **info})
    log(f"GATE {tag}: {'PASS' if ok else 'FAIL'} {info}")
    return ok, info


def wait_gate(tag, max_s=600):
    t0 = time.time()
    while True:
        ok, info = gate(tag)
        if ok:
            return True, info
        if time.time() - t0 > max_s:
            return False, info
        time.sleep(15)


def clean_env():
    env = dict(os.environ)
    for k in list(env):
        if k.startswith("GGML_VK") or k.startswith("GGML_CUDA"):
            del env[k]
    return env


# ---------------- prompts ----------------
PARA = ("The history of the steam engine stretches from "
        "the aeolipile of Hero of Alexandria through the "
        "atmospheric engines of Newcomen and the separate "
        "condenser of James Watt, whose improvements in "
        "efficiency turned a mine pump into the prime mover "
        "of the industrial revolution, driving factories, "
        "locomotives and steamships across the nineteenth "
        "century world. ")
BODY = PARA * 55
HEAD = ("Read the following passage carefully and answer the "
        "question at the end.\n\n")
PROMPT_A = (HEAD + BODY +
            "\nQuestion: Summarise the passage in one sentence.\nAnswer:")
PROMPT_B = (HEAD + BODY +
            "\nQuestion: Name three inventions or machines mentioned "
            "in the passage.\nAnswer:")

OCEAN = [
    "The deep ocean begins where sunlight fades, roughly two hundred metres below the surface.",
    "In the midnight zone, no light from the sun ever reaches, and the water stays near four degrees Celsius.",
    "Many creatures there make their own light through bioluminescence, flashing signals into the dark.",
    "The pressure at a depth of one thousand metres is about one hundred times the pressure at sea level.",
    "Hydrothermal vents pour out water heated by magma, sometimes hotter than three hundred degrees.",
    "Around those vents, whole communities of animals live without any energy from the sun at all.",
    "Giant tube worms grow in clusters near the vents and host bacteria inside their bodies.",
    "The bacteria convert chemicals from the vent water into food the worms can use.",
    "Oceanographers explore these regions with remotely operated vehicles carrying cameras and robotic arms.",
    "Some submersibles, like Alvin, carry human pilots down nearly five thousand metres.",
    "The Mariana Trench is the deepest known place in the ocean, almost eleven kilometres down.",
    "Only a handful of people have ever visited the bottom of that trench.",
    "Sperm whales dive for more than an hour to hunt squid in the cold dark water.",
    "The vampire squid drifts in oxygen-poor water and eats falling scraps called marine snow.",
    "Marine snow is a slow rain of dead plankton, waste, and debris from the sunlit world above.",
    "Almost everything living in the deep ocean depends on that falling food.",
    "Cold-water corals build reefs in the dark that can be thousands of years old.",
    "Some deep-sea fish have enormous stomachs so they can swallow prey larger than themselves.",
    "The anglerfish dangles a glowing lure in front of needle-sharp teeth.",
    "Glass sponges have skeletons made of silica that can channel light like fibre optics.",
    "Underwater volcanoes create new seafloor as tectonic plates pull apart at mid-ocean ridges.",
    "The Mid-Atlantic Ridge runs the length of the Atlantic Ocean like a stitched seam.",
    "Black smokers are chimneys of mineral deposits that grow around the hottest vents.",
    "Scientists have found microbes living inside rocks far beneath the seafloor.",
    "These discoveries changed ideas about where life can exist, including on other worlds.",
    "The icy moons Europa and Enceladus may hide oceans beneath their frozen shells.",
    "If vents exist on those moons, they could shelter life far from the sun.",
    "Mapping the seafloor is slow work, and most of it remains less mapped than the Moon.",
    "Sonar from ships sends sound pulses down and times the echo to measure depth.",
    "Autonomous gliders now patrol the oceans for months, rising and sinking on tiny amounts of power.",
    "They measure temperature, salt, and oxygen and radio the data home when they surface.",
    "Deep currents carry cold water from the poles toward the equator over centuries.",
    "This slow circulation moves heat and nutrients around the whole planet.",
    "A parcel of water sinking near Greenland may not return to the surface for a thousand years.",
    "Brine pools on the seafloor are so salty that they form shimmering underwater lakes.",
    "Fish that swim into a brine pool can die from the shock of its chemistry.",
    "The deep ocean stores enormous amounts of carbon in its sediments.",
    "Buried plankton remains slowly turn into oil and gas under heat and pressure.",
    "Mining companies now eye mineral nodules scattered across the abyssal plains.",
    "Environmental groups warn that mining could destroy habitats that took millennia to form.",
    "Every expedition to the deep returns with species nobody has ever described.",
    "Researchers estimate that most deep-sea species are still unknown to science.",
]
rng = random.Random(20261129)
parts, total = [], 0
while total < 14500:
    s = rng.choice(OCEAN)
    parts.append(s)
    total += len(s) + 1
PROMPT_C = (HEAD + " ".join(parts) +
            "\nQuestion: What is this passage mostly about?\nAnswer:")


# ---------------- item 24: cache reuse ----------------
def http_post(path, payload, timeout=900):
    req = urllib.request.Request(
        BASE + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def http_get(path, timeout=10):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return r.status


PROMPT_EVAL_RE = re.compile(
    r"prompt eval time\s*=\s*([\d.]+) ms /\s*(\d+) tokens")
EVAL_RE = re.compile(r"(?<!prompt )eval time\s*=\s*([\d.]+) ms /\s*(\d+) tokens")


def log_tail_since(pos):
    try:
        with open(SRVLOG, "r", encoding="utf-8", errors="replace") as f:
            f.seek(pos)
            data = f.read()
            return data, f.tell()
    except FileNotFoundError:
        return "", pos


def chat(prompt, label):
    pos = 0
    try:
        pos = os.path.getsize(SRVLOG)
    except OSError:
        pass
    t0 = time.time()
    resp = http_post("/v1/chat/completions", {
        "model": "local",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": 48})
    wall = time.time() - t0
    time.sleep(1.0)  # let the server flush its timing lines
    seg, _ = log_tail_since(pos)
    pe = PROMPT_EVAL_RE.findall(seg)
    ev = EVAL_RE.findall(seg)
    cache_lines = [ln.strip() for ln in seg.splitlines()
                   if "cache" in ln.lower() or "n_past" in ln][-6:]
    tm = resp.get("timings") or {}
    usage = resp.get("usage") or {}
    out = {
        "label": label,
        "wall_s_secondary": round(wall, 2),
        "api_timings": {"prompt_n": tm.get("prompt_n"),
                        "prompt_ms": tm.get("prompt_ms"),
                        "prompt_per_second": tm.get("prompt_per_second"),
                        "predicted_n": tm.get("predicted_n"),
                        "predicted_ms": tm.get("predicted_ms")},
        "usage_prompt_tokens": usage.get("prompt_tokens"),
        "log_prompt_eval": [{"ms": float(a), "tokens": int(b)}
                            for a, b in pe],
        "log_eval": [{"ms": float(a), "tokens": int(b)} for a, b in ev],
        "cache_log_lines": cache_lines,
    }
    RESULTS["item24"][label] = out
    log(f"REQ {label}: {json.dumps(out)[:600]}")
    return out


def item24():
    ok, _ = wait_gate("item24-server-start")
    if not ok:
        RESULTS["item24"]["error"] = "gate never passed"
        return
    if os.path.exists(SRVLOG):
        os.remove(SRVLOG)
    args = [SERVER, "-m", MODEL, "-ngl", "99", "-fa", "1",
            "-c", "16384", "-ctk", "q8_0", "-ctv", "q8_0",
            "-np", "1", "--cache-reuse", "256",
            "--host", "127.0.0.1", "--port", str(PORT)]
    log("SERVER START:", " ".join(args))
    lf = open(SRVLOG, "wb")
    proc = subprocess.Popen(args, stdout=lf, stderr=lf, env=clean_env())
    try:
        t0 = time.time()
        up = False
        while time.time() - t0 < 300:
            if proc.poll() is not None:
                log("SERVER EXITED EARLY rc:", proc.returncode)
                break
            try:
                if http_get("/health", timeout=5) == 200:
                    up = True
                    break
            except Exception:
                pass
            time.sleep(2)
        RESULTS["item24"]["server_up"] = up
        log("SERVER UP:", up, f"after {time.time()-t0:.1f}s")
        if not up:
            return
        chat(PROMPT_A, "req1_full_prefix")
        chat(PROMPT_B, "req2_same_prefix_new_suffix")
        chat(PROMPT_C, "req3_control_different_prompt")
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=30)
        except Exception:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                           capture_output=True, timeout=60)
        lf.close()
        time.sleep(3)
        log("AFTER SERVER STOP, llama procs:", llama_procs())


# ---------------- item 26: no-mmap A/B ----------------
ROW_RE = re.compile(r"(pp512|pp4096|tg128)\s*\|\s*([0-9]+\.[0-9]+)")
HDR_MARK = "| model"


def run_bench_arm(label, extra_args):
    ok, _ = wait_gate(f"item26-{label}")
    if not ok:
        RESULTS["item26"][label] = {"error": "gate never passed"}
        return
    args = [BENCH, "-m", MODEL, "-ngl", "99", "-fa", "1",
            "-ctk", "q8_0", "-ctv", "q8_0",
            "-p", "512,4096", "-n", "128", "-d", "0", "-r", "5"] + extra_args
    log(f"BENCH {label}:", " ".join(args))
    t0 = time.time()
    t_header = None
    t_first_row = None
    rows = {}
    proc = subprocess.Popen(args, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            errors="replace", env=clean_env())
    for line in proc.stdout:
        now = time.time()
        if t_header is None and HDR_MARK in line:
            t_header = now - t0
        m = ROW_RE.search(line)
        if m:
            if t_first_row is None:
                t_first_row = now - t0
            rows[m.group(1)] = float(m.group(2))
    proc.wait(timeout=1200)
    out = {"rows_tok_s": rows, "rc": proc.returncode,
           "start_to_table_header_s": (round(t_header, 2)
                                       if t_header is not None else None),
           "start_to_first_row_s": (round(t_first_row, 2)
                                    if t_first_row is not None else None),
           "total_wall_s": round(time.time() - t0, 2)}
    RESULTS["item26"][label] = out
    log(f"BENCH {label} RESULT: {json.dumps(out)}")


def run_cli_load(label, extra_args):
    """Secondary load-time probe: llama-cli prints 'load time = X ms'."""
    ok, _ = wait_gate(f"item26-cli-{label}")
    if not ok:
        RESULTS["item26"][f"cli_{label}"] = {"error": "gate never passed"}
        return
    args = [CLI, "-m", MODEL, "-ngl", "99", "-fa", "1",
            "-ctk", "q8_0", "-ctv", "q8_0",
            "-p", "Hi", "-n", "1"] + extra_args
    log(f"CLI {label}:", " ".join(args))
    try:
        r = subprocess.run(args, stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, errors="replace",
                           timeout=300, env=clean_env())
        text = (r.stdout or "") + (r.stderr or "")
        m = re.search(r"load time\s*=\s*([\d.]+) ms", text)
        RESULTS["item26"][f"cli_{label}"] = {
            "load_time_ms": float(m.group(1)) if m else None, "rc": r.returncode}
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/F", "/IM", "llama-cli.exe"],
                       capture_output=True, timeout=60)
        RESULTS["item26"][f"cli_{label}"] = {"error": "timeout 300s"}
    log(f"CLI {label} RESULT: {json.dumps(RESULTS['item26'][f'cli_{label}'])}")


def item26():
    run_bench_arm("mmap_default", [])
    run_bench_arm("no_mmap", ["-mmp", "0"])
    run_cli_load("mmap_default", [])
    run_cli_load("no_mmap", ["--no-mmap"])


def main():
    log("MODEL exists:", os.path.exists(MODEL))
    log("SERVER exists:", os.path.exists(SERVER))
    log("BENCH exists:", os.path.exists(BENCH))
    item24()
    item26()
    ok, info = gate("final")
    RESULTS["final_gate"] = {"pass": ok, **info}
    RESULTS["leftover_llama_procs"] = llama_procs()
    print("===RESULTS-JSON===", flush=True)
    print(json.dumps(RESULTS, indent=1), flush=True)
    print("===END-RESULTS===", flush=True)


if __name__ == "__main__":
    main()
