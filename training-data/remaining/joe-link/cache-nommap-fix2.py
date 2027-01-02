# cache-nommap-fix2.py - run the no-mmap bench arm with the b12843
# spelling: --load-mode none. Full knob-sweep protocol + a short
# repeat for a second load-time sample.
import json, os, re, subprocess, sys, time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BIN = r"D:\YourProject\moe-arm2\vulkan-official\b12843"
BENCH = os.path.join(BIN, "llama-bench.exe")
MODEL = (r"~\.lmstudio\models\unsloth"
         r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
         r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
RESULTS = {}
ROW_RE = re.compile(r"(pp512|pp4096|tg128)\s*\|\s*([0-9]+\.[0-9]+)")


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
    try:
        ram = free_ram_gb()
        ded, shr = gpu_mem()
        procs = llama_procs()
    except Exception as e:
        log(f"GATE {tag}: ERROR {e}")
        return False
    ok = ram > 8.0 and shr < 400 and ded < 2500 and not procs
    log(f"GATE {tag}: {'PASS' if ok else 'FAIL'} "
        f"ram={ram} ded={ded} shr={shr} procs={procs}")
    return ok


def wait_gate(tag, max_s=600):
    t0 = time.time()
    while True:
        if gate(tag):
            return True
        if time.time() - t0 > max_s:
            return False
        time.sleep(15)


def clean_env():
    env = dict(os.environ)
    for k in list(env):
        if k.startswith("GGML_VK") or k.startswith("GGML_CUDA"):
            del env[k]
    return env


def run_bench(label, args, timeout=1200):
    if not wait_gate(label):
        RESULTS[label] = {"error": "gate never passed"}
        return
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
        if t_header is None and "| model" in line:
            t_header = now - t0
        m = ROW_RE.search(line)
        if m:
            if t_first_row is None:
                t_first_row = now - t0
            rows[m.group(1)] = float(m.group(2))
    proc.wait(timeout=120)
    RESULTS[label] = {
        "rc": proc.returncode, "rows_tok_s": rows,
        "start_to_table_header_s": (round(t_header, 2)
                                    if t_header is not None else None),
        "start_to_first_row_s": (round(t_first_row, 2)
                                 if t_first_row is not None else None),
        "total_wall_s": round(time.time() - t0, 2)}
    log(f"BENCH {label} RESULT: {json.dumps(RESULTS[label])}")


BASE = [BENCH, "-m", MODEL, "-ngl", "99", "-fa", "1",
        "-ctk", "q8_0", "-ctv", "q8_0"]
FULL = BASE + ["-p", "512,4096", "-n", "128", "-d", "0", "-r", "5"]
SHORT = BASE + ["-p", "512", "-n", "128", "-d", "0", "-r", "1"]

run_bench("loadmode_none_full", FULL + ["--load-mode", "none"])
run_bench("loadmode_none_short_repeat", SHORT + ["--load-mode", "none"])
run_bench("loadmode_mmap_short", SHORT + ["--load-mode", "mmap"])
gate("final")
RESULTS["leftover_llama_procs"] = llama_procs()
print("===RESULTS-JSON===", flush=True)
print(json.dumps(RESULTS, indent=1), flush=True)
print("===END-RESULTS===", flush=True)
