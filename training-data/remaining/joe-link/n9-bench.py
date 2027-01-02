# n9-bench.py -- N9 job C: gate + bench PR32395 branch build vs
# b12843 baseline, same session, standard protocol.
# pp4096 + tg128, -r 5, fresh process per arm. ASCII only.
import json
import os
import subprocess
import sys
import threading
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BRANCH = (r"D:\YourProject\moe-arm2\pr32395-build\build\bin"
          r"\Release\llama-bench.exe")
BASE = (r"D:\YourProject\moe-arm2\vulkan-official\b12843"
        r"\llama-bench.exe")
MODEL = (r"~\.lmstudio\models\unsloth"
         r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
         r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
ARGS = ["-m", MODEL, "-ngl", "99", "-fa", "1",
        "-ctk", "q8_0", "-ctv", "q8_0",
        "-p", "4096", "-n", "128", "-d", "0", "-r", "5",
        "-o", "json"]


def log(*a):
    print(*a, flush=True)


def ps(cmd, timeout=120):
    r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                       capture_output=True, text=True, timeout=timeout)
    return r.stdout


def gpu_mem():
    out = ps("$d=(Get-Counter '\\GPU Adapter Memory(*)\\Dedicated "
             "Usage').CounterSamples|Measure-Object -Property "
             "CookedValue -Sum;$s=(Get-Counter '\\GPU Adapter "
             "Memory(*)\\Shared Usage').CounterSamples|"
             "Measure-Object -Property CookedValue -Sum;"
             "Write-Output ([math]::Round($d.Sum/1MB,1));"
             "Write-Output ([math]::Round($s.Sum/1MB,1))")
    lines = [x.strip() for x in out.strip().splitlines() if x.strip()]
    return float(lines[0]), float(lines[1])


def free_ram_gb():
    out = ps("$o=Get-CimInstance Win32_OperatingSystem;"
             "Write-Output ([math]::Round($o.FreePhysicalMemory/1MB,2))")
    return float(out.strip().splitlines()[-1])


def llama_procs():
    out = subprocess.run(["tasklist"], capture_output=True,
                         text=True, timeout=60).stdout.lower()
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


def run_arm(label, exe):
    env = dict(os.environ)
    for k in list(env):
        if k.startswith("GGML_VK") or k.startswith("GGML_CUDA"):
            del env[k]
    cmd = [exe] + ARGS
    log(f"RUN {label}: {exe}")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True,
                            env=env)
    max_shr = [0.0]
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            try:
                _, shr = gpu_mem()
                if shr > max_shr[0]:
                    max_shr[0] = shr
            except Exception:
                pass
            stop.wait(5)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    try:
        out, err = proc.communicate(timeout=1800)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
        stop.set()
        log(f"RUN {label}: TIMEOUT")
        return None
    stop.set()
    dev = [ln for ln in (err or "").splitlines()
           if "ggml_vulkan: 0" in ln]
    if dev:
        log(f"RUN {label} device: {dev[0].strip()}")
    res = {"label": label, "rc": proc.returncode,
           "max_shr_mb": round(max_shr[0], 1)}
    if proc.returncode != 0:
        res["tail"] = (out + err)[-800:]
        log(f"RUN {label}: FAIL rc={proc.returncode} "
            f"tail={(out + err)[-400:]}")
        return res
    if max_shr[0] > 1000:
        res["reason"] = "shared spill"
        log(f"RUN {label}: DISCARD spill {max_shr[0]:.0f} MB")
        return res
    try:
        rows = json.loads(out[out.index("["):])
    except Exception as e:
        res["reason"] = f"parse {e}"
        res["tail"] = out[-800:]
        log(f"RUN {label}: PARSE FAIL {e}")
        return res
    for row in rows:
        if row.get("n_gen") == 0 and row.get("n_prompt") == 4096:
            res["pp4096"] = (row.get("avg_ts"),
                             row.get("stddev_ts"))
        elif row.get("n_prompt") == 0 and row.get("n_gen") == 128:
            res["tg128"] = (row.get("avg_ts"),
                            row.get("stddev_ts"))
    log(f"RUN {label}: {res}")
    return res


log("branch exe exists:", os.path.isfile(BRANCH))
log("base exe exists:", os.path.isfile(BASE))
log("model exists:", os.path.isfile(MODEL))

results = {}
if gate("pre"):
    results["branch"] = run_arm("branch-pr32395", BRANCH)
    time.sleep(10)
    if gate("mid"):
        results["baseline"] = run_arm("baseline-b12843", BASE)
    else:
        log("mid gate failed - baseline not run")
else:
    log("pre gate failed - nothing run")

time.sleep(5)
gate("post")
log("RESULTS:", json.dumps(results, indent=1))
print("\nN9-BENCH DONE", flush=True)
