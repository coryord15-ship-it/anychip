# ==== Leg-2 placement proof v2: llama-server -v per arm (server
# starts/stops cleanly; verbose turns on the loader's per-tensor
# override debug lines). Spot-check discriminating tensors + count.
import ctypes, json, os, re, subprocess, time
import urllib.request

try:
    _k = ctypes.windll.kernel32
    _k.SetPriorityClass(_k.GetCurrentProcess(), 0x00004000)
except Exception:
    pass

BIN_DIR = r"D:\tools\llamacpp-vulkan-current"
SERVER = os.path.join(BIN_DIR, "llama-server.exe")
WORK = r"D:\tools\hot-expert-leg2"
MODEL = (r"D:\models\llm\unsloth\Qwen4-35B-A3B-GGUF"
         r"\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
PORT = 18095
POOLED = [3, 6, 7, 10, 15, 19, 20, 22, 23, 24, 25, 26, 27, 28, 29,
          31, 32, 34, 36, 37]


def result_line(kind, rec):
    print("RESULT " + json.dumps({"kind": kind, **rec},
                                 separators=(",", ":")), flush=True)


def ot_string(layers):
    return ",".join(
        r"blk\.%d\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU" % i
        for i in layers)


def wait_health(proc, timeout_s=300):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{PORT}/health",
                    timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


env = dict(os.environ)
env["GGML_VK_VISIBLE_DEVICES"] = "0"
env["HF_HUB_OFFLINE"] = "1"
for arm, extra in (("stock", ["--n-cpu-moe", "20"]),
                   ("pooled", ["-ot", ot_string(POOLED)])):
    log_path = os.path.join(WORK, f"probe2-{arm}-server.log")
    args = [SERVER, "-m", MODEL, "-ngl", "99", "-c", "512",
            "-np", "1", "-t", "8", "--host", "127.0.0.1",
            "--port", str(PORT), "-v"] + extra
    with open(log_path, "wb") as logf:
        proc = subprocess.Popen(args, stdout=logf,
                                stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL,
                                cwd=BIN_DIR, env=env)
        ok = wait_health(proc)
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=30)
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        out = f.read()
    ovr = [ln for ln in out.splitlines() if "overridden" in ln]
    probes = {}
    for probe in ("blk.0.ffn_gate_exps", "blk.2.ffn_gate_exps",
                  "blk.6.ffn_gate_exps", "blk.29.ffn_gate_exps"):
        hit = [ln for ln in ovr if probe in ln]
        probes[probe] = ("CPU" if hit and "CPU" in hit[0]
                         else "set-other" if hit else None)
    bufs = [ln.strip()[-110:] for ln in out.splitlines()
            if re.search(r"buffer size|offloaded", ln)][:6]
    result_line("probe2", {"arm": arm, "health_ok": ok,
                           "n_overridden": len(ovr), "probes": probes,
                           "buffer_lines": bufs})
print("=== HOT-EXPERT-LEG2-PROBE2 DONE (status=done) ===", flush=True)
