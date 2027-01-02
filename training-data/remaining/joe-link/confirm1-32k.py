# confirm1-32k.py -- Bob review #16, point 1:
# 32K in REAL SERVING on Vulkan variant A.
# b12843 llama-server, Q3_K_XL, -c 32768,
# -ctk q8_0 -ctv q4_0 (N4's variant A),
# -fa 1, --ubatch-size 2048, -t 12 -np 1
# -ngl 99. ONE conversation grown turn by
# turn to ~30K tokens, N7's exact method
# (server-tokenized filler, temp 0, 150 max
# tokens, full history resent each turn,
# server never restarted), logging
# server-reported per-turn decode AND shared
# GPU memory at every checkpoint.
# Bob's line: decode stays > 100 tok/s and
# does not slide over time -> Vulkan takes
# 32K.
# Also answers Bob's side question as far as
# software can: which graphics adapter each
# connected display is attached to
# (EnumDisplayDevices + Win32_VideoController
# + Win32_DesktopMonitor). Display settings
# are NOT changed.
# Clean-machine gate before the server start.
# Mid-run discard rule (N7's re-aimed rule,
# shared threshold widened because the ~1.1 GB
# shared allocation at 32K is the phenomenon
# under observation -- N4 measured peak
# 1,156 MB in bench): DISCARD on shared GPU
# > 2500 MB (ballooning well past N4's peak),
# free RAM < 5 GB (exhaustion), or free RAM
# falling > 1.5 GB below the post-load
# reading (a mid-run state change). One
# rerun behind a fresh gate if discarded.
# ASCII only.
import json
import os
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

VK = r"D:\YourProject\moe-arm2\vulkan-official\b12843"
SERVER = os.path.join(VK, "llama-server.exe")
Q3 = (r"~\.lmstudio\models\unsloth"
      r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
      r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
PORT = 18099
BASE = f"http://127.0.0.1:{PORT}"
LM = "http://127.0.0.1:1298"
TMP = os.environ.get("TEMP", r"C:\Windows\Temp")

GATE_RAM_MIN_GB = 8.0
GATE_SHARED_MAX_MB = 400.0
GATE_DED_MAX_MB = 2500.0
TRIP_SHARED_MB = 2500.0
TRIP_RAM_MIN_GB = 5.0
TRIP_RAM_DROP_GB = 1.5

USER_TOKENS_TARGET = 1300
GEN_TOKENS = 150
MAX_TURNS = 26
STOP_DEPTH = 29500

FILLER_A = (
    "The harbour town kept its records in a long "
    "ledger bound in green cloth, and every spring "
    "the clerk copied the winter's entries into a "
    "second book so that the harbourmaster could "
    "compare the tides, the catches, and the "
    "repairs to the breakwater year by year. ")
FILLER_B = (
    "On the hill above the town stood a signal "
    "station with a flag pole, a brass telescope, "
    "and a shelf of charts that smelled of salt "
    "and lamp oil. The keeper logged every ship "
    "that passed the point and noted the weather "
    "in a hand so steady it never changed in "
    "forty years of service. ")


def http(base, path, payload=None, timeout=30):
    url = base + path
    if payload is None:
        req = urllib.request.Request(url)
    else:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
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

    walk(http(LM, "/api/v0/models", timeout=15))
    return found


def ram_free_gb():
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-CimInstance Win32_OperatingSystem) | "
         "ForEach-Object { '{0:N1}' -f "
         "($_.FreePhysicalMemory/1MB) }"],
        capture_output=True, text=True, timeout=60)
    try:
        return float((r.stdout or "0").strip().replace(",", ""))
    except ValueError:
        return -1.0


def gpu_mem():
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "$d = (Get-Counter '\\GPU Adapter Memory(*)\\"
             "Dedicated Usage').CounterSamples | "
             "Measure-Object -Property CookedValue -Sum; "
             "$s = (Get-Counter '\\GPU Adapter Memory(*)\\"
             "Shared Usage').CounterSamples | "
             "Measure-Object -Property CookedValue -Sum; "
             "'{0:N0} {1:N0}' -f ($d.Sum/1MB), ($s.Sum/1MB)"],
            capture_output=True, text=True, timeout=45)
        parts = (r.stdout or "").strip().replace(",", "").split()
        if len(parts) >= 2:
            return (float(parts[0]), float(parts[1]))
    except Exception:
        pass
    return None


def llama_procs():
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "Get-Process llama-server,llama-bench "
         "-ErrorAction SilentlyContinue | "
         "ForEach-Object { $_.Id }"],
        capture_output=True, text=True, timeout=60)
    return (r.stdout or "").strip()


def gate(tag):
    ok = True
    loaded = lm_loaded()
    ram = ram_free_gb()
    gpu = gpu_mem()
    procs = llama_procs()
    print(f"  GATE[{tag}]: LM loaded: "
          f"{loaded if loaded else '(none)'}; RAM free "
          f"{ram:.1f} GB; GPU (ded, shared MB): {gpu}; "
          f"llama procs: {procs or '(none)'}",
          flush=True)
    if loaded:
        ok = False
    if ram <= GATE_RAM_MIN_GB:
        ok = False
    if gpu is None or gpu[1] > GATE_SHARED_MAX_MB \
            or gpu[0] > GATE_DED_MAX_MB:
        ok = False
    if procs:
        ok = False
    print(f"  GATE[{tag}]: {'PASS' if ok else 'FAIL'}",
          flush=True)
    return ok


def gate_wait(tag, tries=6):
    for i in range(tries):
        if gate(f"{tag}#{i + 1}"):
            return True
        time.sleep(25)
    return False


def ps_out(cmd, timeout=120):
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command", cmd],
        capture_output=True, text=True, timeout=timeout)
    return ((r.stdout or "") + (r.stderr or "")).strip()


def display_info():
    print("=== DISPLAY / ADAPTER ENUMERATION ===",
          flush=True)
    print("-- Win32_VideoController --", flush=True)
    print(ps_out(
        "Get-CimInstance Win32_VideoController | "
        "ForEach-Object { $_.Name + ' | driver ' + "
        "$_.DriverVersion + ' | current res ' + "
        "$_.CurrentHorizontalResolution + 'x' + "
        "$_.CurrentVerticalResolution + ' | status ' "
        "+ $_.Status }"), flush=True)
    print("-- Win32_DesktopMonitor --", flush=True)
    print(ps_out(
        "Get-CimInstance Win32_DesktopMonitor | "
        "ForEach-Object { $_.Name + ' | ' + "
        "$_.PNPDeviceID + ' | ' + $_.ScreenWidth + "
        "'x' + $_.ScreenHeight + ' | status ' + "
        "$_.Status }"), flush=True)
    print("-- EnumDisplayDevices (adapter per "
          "display; StateFlags 1=attached, "
          "4=primary) --", flush=True)
    cs = r'''
Add-Type @"
using System;
using System.Runtime.InteropServices;
public class Disp {
  [StructLayout(LayoutKind.Sequential, CharSet=CharSet.Ansi)]
  public struct DISPLAY_DEVICE {
    public int cb;
    [MarshalAs(UnmanagedType.ByValTStr, SizeConst=32)] public string DeviceName;
    [MarshalAs(UnmanagedType.ByValTStr, SizeConst=128)] public string DeviceString;
    public int StateFlags;
    [MarshalAs(UnmanagedType.ByValTStr, SizeConst=128)] public string DeviceID;
    [MarshalAs(UnmanagedType.ByValTStr, SizeConst=128)] public string DeviceKey;
  }
  [DllImport("user32.dll", CharSet=CharSet.Ansi)]
  public static extern bool EnumDisplayDevices(string lpDevice, uint iDevNum, ref DISPLAY_DEVICE lpDisplayDevice, uint dwFlags);
}
"@
$i = 0
while ($true) {
  $dd = New-Object Disp+DISPLAY_DEVICE
  $dd.cb = [Runtime.InteropServices.Marshal]::SizeOf($dd)
  if (-not [Disp]::EnumDisplayDevices($null, $i, [ref]$dd, 0)) { break }
  "ADAPTER $i: $($dd.DeviceName) | $($dd.DeviceString) | StateFlags=$($dd.StateFlags) | ID=$($dd.DeviceID)"
  $j = 0
  while ($true) {
    $md = New-Object Disp+DISPLAY_DEVICE
    $md.cb = [Runtime.InteropServices.Marshal]::SizeOf($md)
    if (-not [Disp]::EnumDisplayDevices($dd.DeviceName, $j, [ref]$md, 0)) { break }
    "  MONITOR $j: $($md.DeviceString) | StateFlags=$($md.StateFlags) | ID=$($md.DeviceID)"
    $j++
  }
  $i++
}
'''
    print(ps_out(cs, timeout=180), flush=True)
    print("=== END DISPLAY INFO ===", flush=True)


def tokenize(text):
    r = http(BASE, "/tokenize", {"content": text},
             timeout=120)
    return len(r.get("tokens", []))


def make_filler(seed, target_tokens):
    base = FILLER_A if seed % 2 == 0 else FILLER_B
    text = (f"Record section {seed}. " + base * 4)
    n = tokenize(text)
    if n == 0:
        return text
    reps = max(1, int(target_tokens / n))
    text = (f"Record section {seed}. " + base * 4 * reps)
    n = tokenize(text)
    while n > target_tokens + 120:
        text = text[: -len(base)]
        n = tokenize(text)
    return text


def chat_turn(messages):
    r = http(BASE, "/v1/chat/completions",
             {"messages": messages,
              "max_tokens": GEN_TOKENS,
              "temperature": 0},
             timeout=1200)
    tm = r.get("timings", {}) or {}
    content = ""
    try:
        content = r["choices"][0]["message"]["content"] or ""
    except Exception:
        pass
    return tm, content


def run_session(attempt):
    print(f"===== CONFIRM 1 attempt {attempt} =====",
          flush=True)
    print(f"  server: {SERVER}", flush=True)
    if not gate_wait("c1-pre"):
        print("  GATE NEVER PASSED, aborted", flush=True)
        return None
    logpath = os.path.join(
        TMP, f"confirm1-32k-a{attempt}.log")
    args = [SERVER, "-m", Q3, "--host", "127.0.0.1",
            "--port", str(PORT), "-c", "32768",
            "-t", "12", "-np", "1", "-ngl", "99",
            "-fa", "1", "-ctk", "q8_0",
            "-ctv", "q4_0",
            "--ubatch-size", "2048"]
    print("  launch:", " ".join(args), flush=True)
    proc = None
    degraded = False
    result = {"attempt": attempt, "turns": []}
    try:
        lf = open(logpath, "w")
        proc = subprocess.Popen(
            args, stdout=lf, stderr=subprocess.STDOUT,
            cwd=VK)
        print("  server pid:", proc.pid, flush=True)
        deadline = time.time() + 420
        healthy = False
        while time.time() < deadline:
            if proc.poll() is not None:
                print("  SERVER EXITED EARLY, rc:",
                      proc.returncode, flush=True)
                break
            try:
                http(BASE, "/health", timeout=5)
                healthy = True
                break
            except Exception:
                time.sleep(4)
        if not healthy:
            print("  NOT HEALTHY within 420s; log tail:",
                  flush=True)
            try:
                lf.flush()
                with open(logpath, errors="replace") as f:
                    print(f.read()[-3000:], flush=True)
            except OSError:
                pass
            return None
        g = gpu_mem()
        result["gpu_loaded"] = g
        result["ram_loaded"] = ram_free_gb()
        print(f"  healthy; GPU loaded: {g}; RAM free "
              f"{result['ram_loaded']:.1f} GB", flush=True)
        try:
            lf.flush()
            with open(logpath, errors="replace") as f:
                for line in f:
                    if "version" in line.lower() \
                            and ("build" in line.lower()
                                 or "llama" in line.lower()):
                        print("   |", line.rstrip()[:200],
                              flush=True)
                        break
        except OSError:
            pass
        tm, _ = chat_turn(
            [{"role": "user", "content": "Say OK."}])
        print(f"  warmup: decode "
              f"{tm.get('predicted_per_second', 0):.2f} "
              "tok/s", flush=True)
        messages = []
        ctx = 0
        for turn in range(1, MAX_TURNS + 1):
            filler = make_filler(turn, USER_TOKENS_TARGET)
            user_msg = (
                filler
                + f"\n\nEnd of record section {turn}. "
                  f"In one or two sentences, summarise "
                  f"what section {turn} describes.")
            messages.append({"role": "user",
                             "content": user_msg})
            tm, content = chat_turn(messages)
            pn = tm.get("prompt_n", 0)
            pp = tm.get("prompt_per_second", 0.0)
            dn = tm.get("predicted_n", 0)
            dp = tm.get("predicted_per_second", 0.0)
            ctx = ctx + pn
            depth_at_decode = ctx
            ctx = ctx + dn
            g = gpu_mem()
            ram_now = ram_free_gb()
            row = {"turn": turn, "prompt_n": pn,
                   "prompt_tok_s": pp,
                   "depth": depth_at_decode,
                   "pred_n": dn, "decode_tok_s": dp,
                   "gpu": g, "ram_free": ram_now}
            result["turns"].append(row)
            print(f"  turn {turn}: depth "
                  f"{depth_at_decode} tok; prompt_n {pn} "
                  f"@ {pp:.1f} tok/s; decode {dn} tok @ "
                  f"{dp:.2f} tok/s; GPU {g}; RAM "
                  f"{ram_now:.1f}", flush=True)
            messages.append({"role": "assistant",
                             "content": content})
            ram_floor = max(
                TRIP_RAM_MIN_GB,
                result.get("ram_loaded", 99.0)
                - TRIP_RAM_DROP_GB)
            if (g is not None
                    and g[1] > TRIP_SHARED_MB) \
                    or ram_now < ram_floor:
                degraded = True
                result["degraded_at"] = turn
                print("  !! MACHINE STATE DEGRADED "
                      "mid-run (shared GPU balloon, "
                      "RAM exhaustion, or RAM drop "
                      f"> {TRIP_RAM_DROP_GB} GB below "
                      "post-load)", flush=True)
                break
            if ctx >= STOP_DEPTH:
                print(f"  reached target depth (ctx "
                      f"{ctx} >= {STOP_DEPTH}); stopping",
                      flush=True)
                break
        result["gpu_after"] = gpu_mem()
        result["ram_after"] = ram_free_gb()
    finally:
        if proc is not None:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid),
                 "/T", "/F"], capture_output=True,
                text=True, timeout=30)
            print("  tree killed", flush=True)
        time.sleep(8)
    if degraded:
        print(f"  attempt {attempt} DISCARDED "
              "(machine state)", flush=True)
        result["discarded"] = True
    return result


print("=== guard ===", flush=True)
loaded = lm_loaded()
print("LM loaded:", loaded if loaded else "(none)",
      flush=True)
if loaded:
    print("ABORT: LM Studio not empty.", flush=True)
    sys.exit(0)

display_info()

result = None
for attempt in (1, 2):
    result = run_session(attempt)
    if result is None:
        break
    if not result.get("discarded"):
        break
    print("  rerunning behind a fresh gate...",
          flush=True)
    time.sleep(20)

print("=== final state ===", flush=True)
print("llama procs left:", llama_procs() or "(none)",
      flush=True)
print("LM loaded:", lm_loaded() or "(none)",
      flush=True)
print("RAM free (GB):", ram_free_gb(), flush=True)
print("GPU (ded, shared MB):", gpu_mem(), flush=True)

print("=== SUMMARY ===", flush=True)
if result is None:
    print("  CONFIRM 1: NO RESULT", flush=True)
else:
    turns = result["turns"]
    print(f"  discarded={result.get('discarded', False)} "
          f"attempt={result['attempt']}", flush=True)
    print(f"  GPU loaded: {result.get('gpu_loaded')}; "
          f"RAM loaded: {result.get('ram_loaded')}",
          flush=True)
    peak_shared = 0.0
    peak_ded = 0.0
    for r in turns:
        if r["gpu"]:
            peak_ded = max(peak_ded, r["gpu"][0])
            peak_shared = max(peak_shared, r["gpu"][1])
        print(f"    turn {r['turn']}: depth {r['depth']}, "
              f"decode {r['decode_tok_s']:.2f} tok/s, "
              f"GPU {r['gpu']}, RAM {r['ram_free']:.1f}",
              flush=True)
    if result.get("gpu_loaded"):
        peak_ded = max(peak_ded, result["gpu_loaded"][0])
        peak_shared = max(peak_shared,
                          result["gpu_loaded"][1])
    print(f"  PEAK GPU: dedicated {peak_ded:.0f} MB, "
          f"shared {peak_shared:.0f} MB", flush=True)
    for target in (8192, 16384, 24576, 30000):
        near = min(turns,
                   key=lambda r: abs(r["depth"] - target),
                   default=None)
        if near:
            print(f"    NEAR {target}: turn "
                  f"{near['turn']} depth {near['depth']} "
                  f"decode {near['decode_tok_s']:.2f} "
                  "tok/s", flush=True)
    if turns:
        deep = [r for r in turns if r["depth"] >= 24000]
        if deep:
            mn = min(r["decode_tok_s"] for r in deep)
            print(f"  DEEP (>=24K) min decode: {mn:.2f} "
                  "tok/s; first deep turn "
                  f"{deep[0]['decode_tok_s']:.2f}, last "
                  f"{deep[-1]['decode_tok_s']:.2f}",
                  flush=True)
print("CONFIRM1 32K DONE", flush=True)
