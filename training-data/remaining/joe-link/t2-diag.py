# t2-diag.py -- T2 diagnostic: the pinned bench
# run came back pp4096 2155.78 +- 1839.7 (bimodal
# reps) and tg128 198.69. Diagnose before any
# verdict is reported:
#  A: pinned -r 3, full stdout head + stderr kept
#     (see where the load log says buffers live)
#  B: pinned -r 5 with GGML_VK_VISIBLE_DEVICES=0
#     (mask the iGPU) -- does pp4096 return to
#     ~4059? Includes a --list-devices under the
#     same env to prove the mask worked.
#  C: three fresh pinned processes, -r 1 each --
#     is the bimodality per-process or per-rep?
# Gate before each arm. ASCII only.
import json
import os
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

VK = r"D:\YourProject\moe-arm2\vulkan-official\b12843"
BENCH = os.path.join(VK, "llama-bench.exe")
Q3 = (r"~\.lmstudio\models\unsloth"
      r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
      r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
LM = "http://127.0.0.1:1298"


def http(path, timeout=15):
    req = urllib.request.Request(LM + path)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def lm_loaded():
    found = []

    def walk(node):
        if isinstance(node, dict):
            if node.get("state") == "loaded" and "id" in node:
                found.append(node["id"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(http("/api/v0/models"))
    return found


def ps(cmd, timeout=60):
    r = subprocess.run(["powershell", "-NoProfile", "-Command",
                        cmd], capture_output=True, text=True,
                       timeout=timeout)
    return (r.stdout or "").strip()


def ram_free_gb():
    out = ps("(Get-CimInstance Win32_OperatingSystem) | "
             "ForEach-Object { '{0:N1}' -f "
             "($_.FreePhysicalMemory/1MB) }")
    try:
        return float(out.splitlines()[-1].replace(",", ""))
    except Exception:
        return -1.0


def gpu_mem():
    try:
        out = ps("$d = (Get-Counter '\\GPU Adapter Memory(*)\\"
                 "Dedicated Usage').CounterSamples | "
                 "Measure-Object -Property CookedValue -Sum; "
                 "$s = (Get-Counter '\\GPU Adapter Memory(*)\\"
                 "Shared Usage').CounterSamples | "
                 "Measure-Object -Property CookedValue -Sum; "
                 "'{0:N0} {1:N0}' -f ($d.Sum/1MB), ($s.Sum/1MB)",
                 timeout=45)
        parts = out.replace(",", "").split()
        if len(parts) >= 2:
            return (float(parts[0]), float(parts[1]))
    except Exception:
        pass
    return None


def llama_procs():
    r = subprocess.run(["tasklist"], capture_output=True,
                       text=True, timeout=60)
    low = (r.stdout or "").lower()
    return [n for n in ("llama-bench.exe", "llama-server.exe",
                        "llama-cli.exe") if n in low]


def gate(tag):
    try:
        loaded = lm_loaded()
    except Exception as e:
        loaded = f"ERR {e!r}"
    ram = ram_free_gb()
    gpu = gpu_mem()
    procs = llama_procs()
    ok = (loaded == [] and ram > 8.0 and not procs
          and gpu is not None and gpu[1] <= 1500.0
          and gpu[0] <= 3000.0)
    print(f"  GATE[{tag}]: LM {loaded}; RAM {ram:.1f} GB; "
          f"GPU {gpu}; procs {procs or '(none)'} -> "
          f"{'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def gate_wait(tag, tries=8):
    for i in range(tries):
        if gate(f"{tag}#{i + 1}"):
            return True
        time.sleep(20)
    return False


def bench(label, reps, env_extra=None, show_logs=False):
    env = dict(os.environ)
    for k in list(env):
        if k.startswith("GGML_VK"):
            del env[k]
    if env_extra:
        env.update(env_extra)
    cmd = [BENCH, "-m", Q3, "--device", "Vulkan0",
           "-ngl", "99", "-fa", "1", "-ctk", "q8_0",
           "-ctv", "q8_0", "-p", "4096", "-n", "128",
           "-r", str(reps), "-o", "json"]
    print(f"RUN {label}: env={env_extra} reps={reps}",
          flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True,
                       timeout=900, env=env)
    out, err = r.stdout or "", r.stderr or ""
    res = {"label": label, "rc": r.returncode}
    if show_logs:
        head = out[:out.index("[")] if "[" in out else out
        print(f"  {label} STDOUT HEAD:\n{head[:2500]}",
              flush=True)
        print(f"  {label} STDERR:\n{err[:4000]}", flush=True)
    try:
        rows = json.loads(out[out.index("["):])
        res["rows"] = rows
        for row in rows:
            np_, ng = row.get("n_prompt"), row.get("n_gen")
            if ng == 0 and np_ == 4096:
                res["pp4096"] = (row.get("avg_ts"),
                                 row.get("stddev_ts"))
            elif np_ == 0 and ng == 128:
                res["tg128"] = (row.get("avg_ts"),
                                row.get("stddev_ts"))
        print(f"  {label}: pp4096={res.get('pp4096')} "
              f"tg128={res.get('tg128')}", flush=True)
    except Exception as e:
        res["parse_error"] = str(e)
        print(f"  {label}: PARSE FAIL {e}", flush=True)
    return res


R = {}
if gate_wait("A-pre"):
    R["A_r3"] = bench("A_r3", 3, show_logs=True)
time.sleep(8)
if gate_wait("B-pre"):
    # prove the mask under the same env first
    env = dict(os.environ)
    env["GGML_VK_VISIBLE_DEVICES"] = "0"
    r = subprocess.run([BENCH, "--list-devices"],
                       capture_output=True, text=True,
                       timeout=120, env=env)
    combo = (r.stdout or "") + (r.stderr or "")
    found = [ln.strip() for ln in combo.splitlines()
             if "Found" in ln or "Vulkan" in ln]
    print("B mask list-devices lines:", found, flush=True)
    R["B_masked_r5"] = bench(
        "B_masked_r5", 5,
        env_extra={"GGML_VK_VISIBLE_DEVICES": "0"})
time.sleep(8)
if gate_wait("C-pre"):
    R["C_procs"] = []
    for i in (1, 2, 3):
        R["C_procs"].append(bench(f"C_proc{i}", 1))
        time.sleep(5)

print("\n=== DIAG SUMMARY ===", flush=True)
print(json.dumps(R, indent=1), flush=True)
print("llama procs:", llama_procs() or "(none)", flush=True)
print("RAM free (GB):", ram_free_gb(), flush=True)
print("GPU agg:", gpu_mem(), flush=True)
print("T2 DIAG DONE", flush=True)
