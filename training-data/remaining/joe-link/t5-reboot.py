# t5-bench.py -- Bob T5: iGPU disabled by Cory in
# Device Manager; rerun T2 exactly as specified,
# twice, two fresh processes, with the 9070 XT's
# shared memory + activity sampled every ~250 ms.
# Bench: b12843 llama-bench -m Q3 --device Vulkan0
#   -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 4096
#   -n 128 -r 5 -o json (T2's specified arm).
# Sampler: one PowerShell process using raw .NET
# PerformanceCounter reads (GPU Adapter Memory,
# per instance; GPU Engine 3D utilization summed
# per adapter) at ~250 ms cadence to a CSV in the
# test folder. Windows exposes no PDH GPU clock
# counter and no SMI tool is installed on this
# box (checked in t5-recon + in-job hunt below),
# so engine utilization is the activity signal
# sampled beside shared memory.
# Gate mirrors t2-speed-pinned.py. ASCII only.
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
FOLDER = r"D:\YourProject\moe-arm2\t5-postreboot"
DEVICE = "Vulkan0"
TG_LO, TG_HI = 201 * 0.99, 201 * 1.01
PP_LO, PP_HI = 4059 * 0.99, 4059 * 1.01
CLIFF_PP = 1000.0

SAMPLER_TMPL = r"""
$ErrorActionPreference = 'SilentlyContinue'
$OutCsv = '__OUTCSV__'
$LuidToken = '__TOKEN__'
$StopFile = '__STOPFILE__'
$MaxSec = 1800
function New-Counters($cat, $counter) {
  $catObj = New-Object System.Diagnostics.PerformanceCounterCategory($cat)
  $list = @()
  foreach ($inst in $catObj.GetInstanceNames()) {
    try {
      $pc = New-Object System.Diagnostics.PerformanceCounter($cat, $counter, $inst, $true)
      $list += ,@($inst, $pc)
    } catch {}
  }
  return $list
}
$ded = New-Counters 'GPU Adapter Memory' 'Dedicated Usage'
$shr = New-Counters 'GPU Adapter Memory' 'Shared Usage'
$eng = @()
try {
  $catObj = New-Object System.Diagnostics.PerformanceCounterCategory('GPU Engine')
  foreach ($inst in $catObj.GetInstanceNames()) {
    if ($inst -like '*engtype_3D*') {
      try {
        $pc = New-Object System.Diagnostics.PerformanceCounter('GPU Engine', 'Utilization Percentage', $inst, $true)
        $eng += ,@($inst, $pc)
      } catch {}
    }
  }
} catch {}
foreach ($p in ($ded + $shr + $eng)) {
  try { [void]$p[1].NextValue() } catch {}
}
$sw = [System.Diagnostics.Stopwatch]::StartNew()
Set-Content -Path $OutCsv -Value 'elapsed_ms,utc,dgpu_ded_mb,dgpu_shr_mb,tot_ded_mb,tot_shr_mb,dgpu_eng3d_util_pct' -Encoding ascii
while ($sw.Elapsed.TotalSeconds -lt $MaxSec) {
  if (Test-Path $StopFile) { break }
  $t0 = $sw.ElapsedMilliseconds
  $utc = (Get-Date).ToUniversalTime().ToString('HH:mm:ss.fff')
  $dDed = 0.0; $dShr = 0.0; $tDed = 0.0; $tShr = 0.0; $util = 0.0
  foreach ($p in $ded) {
    try {
      $v = $p[1].NextValue() / 1MB; $tDed += $v
      if ($p[0] -like "*$LuidToken*") { $dDed = $v }
    } catch {}
  }
  foreach ($p in $shr) {
    try {
      $v = $p[1].NextValue() / 1MB; $tShr += $v
      if ($p[0] -like "*$LuidToken*") { $dShr = $v }
    } catch {}
  }
  foreach ($p in $eng) {
    try {
      if ($p[0] -like "*$LuidToken*") { $util += $p[1].NextValue() }
    } catch {}
  }
  $line = '{0},{1},{2:N1},{3:N1},{4:N1},{5:N1},{6:N1}' -f $t0, $utc, $dDed, $dShr, $tDed, $tShr, $util
  Add-Content -Path $OutCsv -Value $line -Encoding ascii
  $spent = $sw.ElapsedMilliseconds - $t0
  $sleep = 200 - $spent
  if ($sleep -gt 0) { Start-Sleep -Milliseconds $sleep }
}
"""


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


def gpu_mem_agg():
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


def gpu_instances():
    """[(instance, ded_mb, shr_mb)] from one counter pull."""
    out = ps("$cs = (Get-Counter '\\GPU Adapter Memory(*)\\"
             "Dedicated Usage','\\GPU Adapter Memory(*)\\"
             "Shared Usage').CounterSamples; $cs | "
             "ForEach-Object { $_.InstanceName + ' | ' + "
             "$_.Path.Split(')')[-1].Trim() + ' | ' + "
             "[math]::Round($_.CookedValue/1MB,1) }",
             timeout=45)
    ded, shr = {}, {}
    for ln in out.splitlines():
        parts = [p.strip() for p in ln.split("|")]
        if len(parts) != 3:
            continue
        inst, kind, val = parts
        try:
            v = float(val)
        except ValueError:
            continue
        if kind.startswith("\\dedicated"):
            ded[inst] = v
        elif kind.startswith("\\shared"):
            shr[inst] = v
    rows = []
    for inst in sorted(set(list(ded) + list(shr))):
        rows.append((inst, ded.get(inst, 0.0), shr.get(inst, 0.0)))
    return rows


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
    gpu = gpu_mem_agg()
    procs = llama_procs()
    ok = (loaded == [] and ram > 8.0 and not procs
          and gpu is not None and gpu[1] <= 1500.0
          and gpu[0] <= 3000.0)
    print(f"  GATE[{tag}]: LM loaded: {loaded}; RAM free "
          f"{ram:.1f} GB; GPU agg (ded, shr MB): {gpu}; "
          f"procs: {procs or '(none)'} -> "
          f"{'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def gate_wait(tag, tries=8):
    for i in range(tries):
        if gate(f"{tag}#{i + 1}"):
            return True
        time.sleep(20)
    return False


def start_sampler(label, token):
    csv_path = os.path.join(FOLDER, f"samples-{label}.csv")
    stop_path = os.path.join(FOLDER, f"stop-{label}.txt")
    for p in (csv_path, stop_path):
        if os.path.exists(p):
            os.remove(p)
    text = (SAMPLER_TMPL.replace("__OUTCSV__", csv_path)
            .replace("__TOKEN__", token)
            .replace("__STOPFILE__", stop_path))
    proc = subprocess.Popen(
        ["powershell", "-NoProfile", "-Command", text],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ok = False
    for _ in range(20):
        time.sleep(0.5)
        if os.path.exists(csv_path):
            try:
                with open(csv_path) as f:
                    if len(f.readlines()) >= 3:
                        ok = True
                        break
            except OSError:
                pass
    print(f"  sampler[{label}]: pid={proc.pid} csv={csv_path} "
          f"live={ok}", flush=True)
    return proc, csv_path, stop_path


def stop_sampler(proc, stop_path):
    try:
        with open(stop_path, "w") as f:
            f.write("stop")
    except OSError:
        pass
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/PID", str(proc.pid),
                        "/T", "/F"], capture_output=True,
                       text=True, timeout=30)


def summarize_csv(csv_path):
    rows = []
    try:
        with open(csv_path) as f:
            lines = f.read().splitlines()
    except OSError:
        return {"error": "csv missing"}
    for ln in lines[1:]:
        parts = ln.split(",")
        if len(parts) != 7:
            continue
        try:
            rows.append([float(parts[0]), parts[1]]
                        + [float(x) for x in parts[2:]])
        except ValueError:
            continue
    if len(rows) < 2:
        return {"error": f"only {len(rows)} samples"}
    span_ms = rows[-1][0] - rows[0][0]
    cadence = span_ms / max(1, len(rows) - 1)
    busy = [r for r in rows if r[2] > 10000.0]
    res = {"n_samples": len(rows),
           "span_s": round(span_ms / 1000.0, 1),
           "cadence_ms": round(cadence, 0),
           "dgpu_shr_peak_mb": max(r[3] for r in rows),
           "dgpu_shr_mean_busy_mb": (
               round(sum(r[3] for r in busy) / len(busy), 1)
               if busy else None),
           "eng3d_util_peak_pct": max(r[6] for r in rows),
           "eng3d_util_mean_busy_pct": (
               round(sum(r[6] for r in busy) / len(busy), 1)
               if busy else None),
           "busy_samples": len(busy)}
    return res


def run_bench(label, token):
    cmd = [BENCH, "-m", Q3, "--device", DEVICE,
           "-ngl", "99", "-fa", "1", "-ctk", "q8_0",
           "-ctv", "q8_0", "-p", "4096", "-n", "128",
           "-r", "5", "-o", "json"]
    print(f"RUN {label}: {' '.join(cmd)}", flush=True)
    sproc, csv_path, stop_path = start_sampler(label, token)
    t0 = time.time()
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True)
        try:
            out, err = proc.communicate(timeout=1500)
            timed_out = False
        except subprocess.TimeoutExpired:
            subprocess.run(["taskkill", "/PID", str(proc.pid),
                            "/T", "/F"], capture_output=True,
                           text=True, timeout=30)
            out, err = proc.communicate()
            timed_out = True
    finally:
        stop_sampler(sproc, stop_path)
    wall = round(time.time() - t0, 1)
    res = {"label": label, "rc": proc.returncode,
           "timed_out": timed_out, "wall_s": wall,
           "samples_csv": csv_path,
           "trace": summarize_csv(csv_path)}
    print(f"  {label}: rc={res['rc']} timeout={timed_out} "
          f"wall={wall}s trace={res['trace']}", flush=True)
    if timed_out:
        res.update({"ok": False, "reason": "timeout",
                    "stderr_tail": (err or "")[-500:]})
        return res
    try:
        rows = json.loads(out[out.index("["):])
    except Exception as e:
        res.update({"ok": False, "reason": f"parse: {e}",
                    "tail": (out or "")[-500:]})
        return res
    for row in rows:
        np_, ng = row.get("n_prompt"), row.get("n_gen")
        key = None
        if ng == 0 and np_ == 4096:
            key = "pp4096"
        elif np_ == 0 and ng == 128:
            key = "tg128"
        if key:
            res[key] = {"avg": row.get("avg_ts"),
                        "stddev": row.get("stddev_ts"),
                        "samples": row.get("samples_ts")}
    res["ok"] = ("pp4096" in res and "tg128" in res)
    if res["ok"]:
        print(f"  {label}: pp4096 avg={res['pp4096']['avg']} "
              f"samples={res['pp4096']['samples']}", flush=True)
        print(f"  {label}: tg128 avg={res['tg128']['avg']} "
              f"samples={res['tg128']['samples']}", flush=True)
    else:
        res["reason"] = "missing rows"
        res["tail"] = (out or "")[-500:]
    return res


os.makedirs(FOLDER, exist_ok=True)

print("=== boot state (post-reboot check) ===", flush=True)
out = ps("$os = Get-CimInstance Win32_OperatingSystem; "
         "$boot = $os.LastBootUpTime; $up = (Get-Date) - $boot; "
         "'LastBootUpTime=' + $boot.ToString('yyyy-MM-dd "
         "HH:mm:ss') + ' || UptimeMin=' + "
         "[math]::Round($up.TotalMinutes,1)")
print(out, flush=True)
uptime_min = None
for ln in out.splitlines():
    if "UptimeMin=" in ln:
        try:
            uptime_min = float(
                ln.split("UptimeMin=")[1].strip())
        except Exception:
            pass
REBOOTED_OK = uptime_min is not None and uptime_min < 90.0
print(f"uptime_min={uptime_min}; fresh boot (<90 min): "
      f"{REBOOTED_OK}", flush=True)

print("\n=== starting state ===", flush=True)
out = ps("Get-CimInstance Win32_VideoController | "
         "ForEach-Object { $_.Name + ' || Status=' + $_.Status "
         "+ ' || ErrCode=' + $_.ConfigManagerErrorCode }")
print(out, flush=True)
r = subprocess.run([BENCH, "--list-devices"],
                   capture_output=True, text=True, timeout=120)
dev_out = ((r.stdout or "") + (r.stderr or "")).strip()
print(dev_out, flush=True)
one_device = "Found 1 Vulkan devices" in dev_out
xt_ok = "Vulkan0: AMD Radeon RX 9070 XT" in dev_out
print(f"one Vulkan device: {one_device}; Vulkan0 is 9070 XT: "
      f"{xt_ok}", flush=True)

print("\n=== GPU counter sets (clock hunt) ===", flush=True)
out = ps("$sets = Get-Counter -ListSet *GPU*; foreach ($s in "
         "$sets) { 'SET: ' + $s.CounterSetName; $s.Counter | "
         "ForEach-Object { '  CTR: ' + $_ } }", timeout=90)
clock_hits = [ln for ln in out.splitlines()
              if "clock" in ln.lower() or "freq" in ln.lower()
              or "mhz" in ln.lower()]
print("GPU counter sets:", flush=True)
for ln in out.splitlines():
    if ln.startswith("SET:"):
        print(" ", ln, flush=True)
print("clock-like counters:", clock_hits or "(none)",
      flush=True)

print("\n=== amd-smi hunt (scoped) ===", flush=True)
hits = []
for root, cap in ((r"D:\YourProject\moe-arm2", 40000),
                  (r"~\.lmstudio", 120000)):
    n = 0
    if not os.path.isdir(root):
        continue
    for dirpath, _dirs, files in os.walk(root):
        n += len(files)
        for f in files:
            if f.lower() in ("amd-smi.exe", "rocm-smi.exe"):
                hits.append(os.path.join(dirpath, f))
        if n > cap:
            break
print("smi exes:", hits or "(none)", flush=True)

print("\n=== idle baseline (iGPU disabled) ===", flush=True)
inst_rows = gpu_instances()
for inst, d, s in inst_rows:
    print(f"  {inst}: ded {d} MB, shr {s} MB", flush=True)
agg = gpu_mem_agg()
print(f"  aggregate: ded {agg[0]} MB, shr {agg[1]} MB",
      flush=True)
print(f"  RAM free: {ram_free_gb()} GB", flush=True)
dgpu_inst = None
dgpu_token = ""
if inst_rows:
    dgpu_inst = max(inst_rows, key=lambda r: r[1])[0]
    parts = dgpu_inst.split("_")
    if len(parts) >= 3:
        dgpu_token = parts[2].lower()
print(f"  dGPU instance: {dgpu_inst}; sampler token: "
      f"{dgpu_token}", flush=True)

RESULTS = {}
if not REBOOTED_OK:
    print("ABORT: machine does NOT appear freshly rebooted "
          f"(uptime_min={uptime_min}); no benches run",
          flush=True)
elif not (one_device and xt_ok and dgpu_token):
    print("ABORT: starting state not as expected", flush=True)
else:
    for label in ("run1", "run2"):
        if gate_wait(f"{label}-pre"):
            RESULTS[label] = run_bench(label, dgpu_token)
        else:
            print(f"{label}: GATE NEVER PASSED", flush=True)
        time.sleep(10)

print("\n=== VERDICTS ===", flush=True)
for label in ("run1", "run2"):
    r = RESULTS.get(label) or {}
    if r.get("ok"):
        pp, tg = r["pp4096"], r["tg128"]
        cliffs = [s for s in (pp["samples"] or [])
                  if s is not None and s < CLIFF_PP]
        pp_ok = PP_LO <= pp["avg"] <= PP_HI
        tg_ok = TG_LO <= tg["avg"] <= TG_HI
        print(f"{label}: pp4096 avg {pp['avg']:.2f} "
              f"(pass band {PP_LO:.2f}..{PP_HI:.2f}) -> "
              f"{'PASS' if pp_ok else 'FAIL'}; samples="
              f"{pp['samples']}; cliff reps (<{CLIFF_PP:.0f}): "
              f"{cliffs or 'none'}", flush=True)
        print(f"{label}: tg128 avg {tg['avg']:.2f} "
              f"(pass band {TG_LO:.2f}..{TG_HI:.2f}) -> "
              f"{'PASS' if tg_ok else 'FAIL'}; samples="
              f"{tg['samples']}", flush=True)
    else:
        print(f"{label}: NO RESULT {r.get('reason')}",
              flush=True)

print("\n=== final state ===", flush=True)
print("llama procs:", llama_procs() or "(none)", flush=True)
try:
    print("LM loaded:", lm_loaded() or "(none)", flush=True)
except Exception as e:
    print("LM check failed:", repr(e), flush=True)
print("RAM free (GB):", ram_free_gb(), flush=True)
print("GPU agg (ded, shr MB):", gpu_mem_agg(), flush=True)
print("SUMMARY_JSON:", json.dumps(RESULTS), flush=True)
print("T5 POST-REBOOT BENCH DONE", flush=True)
