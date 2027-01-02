# n9-control-test.py -- N9 control: run the SAME tiny cm1-path
# test that crashed on the PR branch (n9-diag5 protocol) against
# the base-commit build, plus --list-devices. Gates first.
# If the tiny run fails, also try GGML_VK_DISABLE_COOPMAT=1 to
# check whether it matches the branch's failure pattern.
# ASCII only.
import json
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"D:\YourProject\moe-arm2\pr32395-build"
BUILDB = os.path.join(ROOT, "build-base")
MODEL = (r"~\.lmstudio\models\unsloth"
         r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
         r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
ARGS = ["-m", MODEL, "-ngl", "99", "-fa", "1",
        "-ctk", "q8_0", "-ctv", "q8_0", "-p", "512",
        "-n", "0", "-r", "1", "-o", "json"]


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
        print(f"GATE {tag}: ERROR {e}", flush=True)
        return False
    ok = ram > 8.0 and shr < 400 and ded < 2500 and not procs
    print(f"GATE {tag}: {'PASS' if ok else 'FAIL'} ram={ram} "
          f"ded={ded} shr={shr} procs={procs}", flush=True)
    return ok


def clean_env(extra=None):
    env = dict(os.environ)
    for k in list(env):
        if k.startswith("GGML_VK") or k.startswith("GGML_CUDA"):
            del env[k]
    if extra:
        env.update(extra)
    return env


exe = None
for cand in (os.path.join(BUILDB, "bin", "Release",
                          "llama-bench.exe"),
             os.path.join(BUILDB, "bin", "llama-bench.exe")):
    if os.path.isfile(cand):
        exe = cand
        break
print("control exe:", exe, flush=True)
print("model exists:", os.path.isfile(MODEL), flush=True)
if not exe:
    print("ABORT: control llama-bench.exe not found", flush=True)
    sys.exit(2)

if not gate("pre-test"):
    print("ABORT: machine not idle; control test not run",
          flush=True)
    sys.exit(2)

print("== no-model device list ==", flush=True)
r = subprocess.run([exe, "--list-devices"], capture_output=True,
                   text=True, timeout=120, env=clean_env())
print("list-devices rc:", r.returncode, flush=True)
print(((r.stdout or "") + (r.stderr or ""))[-800:], flush=True)

print("\n== tiny run pp512 x1 (same as n9-diag5) ==", flush=True)
r = subprocess.run([exe] + ARGS, capture_output=True, text=True,
                   timeout=900, env=clean_env())
print("tiny rc:", r.returncode, flush=True)
print("stdout tail:", (r.stdout or "")[-600:], flush=True)
print("stderr tail:", (r.stderr or "")[-1200:], flush=True)
tiny_rc = r.returncode
pp = None
if tiny_rc == 0:
    try:
        rows = json.loads(r.stdout[r.stdout.index("["):])
        for row in rows:
            if row.get("n_gen") == 0 and row.get("n_prompt") == 512:
                pp = (row.get("avg_ts"), row.get("stddev_ts"))
    except Exception as e:
        print("parse note:", e, flush=True)
    print("tiny pp512:", pp, flush=True)

if tiny_rc != 0:
    print("\n== tiny run with GGML_VK_DISABLE_COOPMAT=1 ==",
          flush=True)
    r2 = subprocess.run([exe] + ARGS, capture_output=True,
                        text=True, timeout=900,
                        env=clean_env({"GGML_VK_DISABLE_COOPMAT":
                                       "1"}))
    print("no-coopmat rc:", r2.returncode, flush=True)
    print("stdout tail:", (r2.stdout or "")[-400:], flush=True)
    print("stderr tail:", (r2.stderr or "")[-600:], flush=True)

gate("post-test")
print("CONTROL TINY RC:", tiny_rc, flush=True)
print("\nN9-CONTROL-TEST DONE", flush=True)
