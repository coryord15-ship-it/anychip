# cache-nommap-fix.py - follow-up: find the correct no-mmap flag form
# for b12843 llama-bench / llama-cli, capture the errors from the
# first attempt, then run the full no-mmap bench arm.
import json, os, re, subprocess, sys, time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BIN = r"D:\YourProject\moe-arm2\vulkan-official\b12843"
BENCH = os.path.join(BIN, "llama-bench.exe")
CLI = os.path.join(BIN, "llama-cli.exe")
MODEL = (r"~\.lmstudio\models\unsloth"
         r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
         r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
RESULTS = {"help": {}, "probe_errors": {}, "arms": {}}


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


def run_capture(args, timeout=1200, stdin=None):
    t0 = time.time()
    proc = subprocess.Popen(args, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            errors="replace", stdin=stdin,
                            env=clean_env())
    lines = []
    t_header = None
    t_first_row = None
    ROW_RE = re.compile(r"(pp512|pp4096|tg128)\s*\|\s*([0-9]+\.[0-9]+)")
    rows = {}
    try:
        for line in proc.stdout:
            now = time.time()
            lines.append(line)
            if t_header is None and "| model" in line:
                t_header = now - t0
            m = ROW_RE.search(line)
            if m:
                if t_first_row is None:
                    t_first_row = now - t0
                rows[m.group(1)] = float(m.group(2))
        proc.wait(timeout=60)
    except Exception as e:
        proc.kill()
        lines.append(f"[wrapper exception: {e}]")
    return {"rc": proc.returncode, "rows": rows,
            "t_header_s": (round(t_header, 2) if t_header is not None
                           else None),
            "t_first_row_s": (round(t_first_row, 2)
                              if t_first_row is not None else None),
            "wall_s": round(time.time() - t0, 2),
            "tail": "".join(lines[-25:])[-3000:]}


BASE = ["-m", MODEL, "-ngl", "99", "-fa", "1",
        "-ctk", "q8_0", "-ctv", "q8_0"]
BENCH_PROTO = BASE + ["-p", "512,4096", "-n", "128", "-d", "0", "-r", "5"]
BENCH_SHORT = BASE + ["-p", "512", "-n", "128", "-d", "0", "-r", "1"]


def main():
    # 1. help text for mmap in both tools
    for name, exe in (("bench", BENCH), ("cli", CLI)):
        r = subprocess.run([exe, "--help"], capture_output=True, text=True,
                           errors="replace", timeout=120, env=clean_env())
        txt = (r.stdout or "") + (r.stderr or "")
        hits = [ln.strip() for ln in txt.splitlines()
                if "mmap" in ln.lower()]
        RESULTS["help"][name] = hits
        log(f"HELP {name} mmap lines: {hits}")

    # 2. reproduce the original failures, capturing output
    if wait_gate("probe"):
        r = run_capture([BENCH] + BENCH_SHORT + ["-mmp", "0"], timeout=300)
        RESULTS["probe_errors"]["bench_-mmp_0"] = {
            "rc": r["rc"], "tail": r["tail"]}
        log("PROBE bench -mmp 0 rc:", r["rc"], "tail:", r["tail"][-400:])
        r = run_capture([CLI] + BASE + ["-p", "Hi", "-n", "1",
                                         "--no-mmap"],
                        timeout=300, stdin=subprocess.DEVNULL)
        RESULTS["probe_errors"]["cli_--no-mmap"] = {
            "rc": r["rc"], "tail": r["tail"]}
        log("PROBE cli --no-mmap rc:", r["rc"], "tail:", r["tail"][-400:])
        # also see what a successful default cli run prints about load
        r = run_capture([CLI] + BASE + ["-p", "Hi", "-n", "1"],
                        timeout=300, stdin=subprocess.DEVNULL)
        load_lines = [ln.strip() for ln in r["tail"].splitlines()
                      if "load" in ln.lower() or "perf" in ln.lower()]
        RESULTS["probe_errors"]["cli_default"] = {
            "rc": r["rc"], "load_lines": load_lines, "tail": r["tail"]}
        log("PROBE cli default rc:", r["rc"], "load lines:", load_lines)

    # 3. candidate no-mmap forms for bench, short-probe each, then full run
    candidates = [["--no-mmap"], ["--mmap", "0"], ["-mmp=0"],
                  ["--mmap=0"]]
    accepted = None
    for cand in candidates:
        if not wait_gate(f"cand-{cand[0]}"):
            continue
        r = run_capture([BENCH] + BENCH_SHORT + cand, timeout=600)
        log(f"CANDIDATE bench {cand}: rc={r['rc']} rows={r['rows']}")
        RESULTS["arms"][f"probe_{'_'.join(cand)}"] = {
            "rc": r["rc"], "rows": r["rows"], "tail": r["tail"][-500:]}
        if r["rc"] == 0 and r["rows"]:
            accepted = cand
            break
    RESULTS["accepted_bench_form"] = accepted
    if accepted:
        if wait_gate("full-no-mmap"):
            r = run_capture([BENCH] + BENCH_PROTO + accepted, timeout=1200)
            RESULTS["arms"]["no_mmap_full"] = r
            log("FULL no-mmap:", json.dumps(
                {k: r[k] for k in ("rc", "rows", "t_header_s",
                                   "t_first_row_s", "wall_s")}))
        # cli load-time with the analogous form, if bench form maps
        cli_form = None
        if accepted == ["--no-mmap"]:
            cli_form = ["--no-mmap"]
        elif accepted in (["--mmap", "0"], ["--mmap=0"]):
            cli_form = ["--mmap", "0"]
        if cli_form and wait_gate("cli-nommap"):
            r = run_capture([CLI] + BASE + ["-p", "Hi", "-n", "1"] +
                            cli_form, timeout=300,
                            stdin=subprocess.DEVNULL)
            load_lines = [ln.strip() for ln in r["tail"].splitlines()
                          if "load" in ln.lower() or "perf" in ln.lower()]
            RESULTS["arms"]["cli_no_mmap"] = {
                "rc": r["rc"], "form": cli_form,
                "load_lines": load_lines, "tail": r["tail"][-1500:]}
            log("CLI no-mmap:", json.dumps(RESULTS["arms"]["cli_no_mmap"])[:800])
    gate("final")
    RESULTS["leftover_llama_procs"] = llama_procs()
    print("===RESULTS-JSON===", flush=True)
    print(json.dumps(RESULTS, indent=1), flush=True)
    print("===END-RESULTS===", flush=True)


if __name__ == "__main__":
    main()
