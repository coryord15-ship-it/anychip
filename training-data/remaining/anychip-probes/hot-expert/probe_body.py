# ==== Leg-2 placement proof: llama-cli -v load per arm; the loader
# logs every tensor whose buffer type is overridden. Spot-check the
# discriminating tensors (blk.0: stock=CPU/pooled=GPU; blk.29:
# stock=GPU/pooled=CPU) and count overrides per arm (expect 60).
import ctypes, json, os, subprocess

try:
    _k = ctypes.windll.kernel32
    _k.SetPriorityClass(_k.GetCurrentProcess(), 0x00004000)
except Exception:
    pass

BIN_DIR = r"D:\tools\llamacpp-vulkan-current"
CLI = os.path.join(BIN_DIR, "llama-cli.exe")
MODEL = (r"D:\models\llm\unsloth\Qwen4-35B-A3B-GGUF"
         r"\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
POOLED = [3, 6, 7, 10, 15, 19, 20, 22, 23, 24, 25, 26, 27, 28, 29,
          31, 32, 34, 36, 37]


def result_line(kind, rec):
    print("RESULT " + json.dumps({"kind": kind, **rec},
                                 separators=(",", ":")), flush=True)


def ot_string(layers):
    return ",".join(
        r"blk\.%d\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU" % i
        for i in layers)


result_line("cli_exists", {"ok": os.path.exists(CLI)})
env = dict(os.environ)
env["GGML_VK_VISIBLE_DEVICES"] = "0"
env["HF_HUB_OFFLINE"] = "1"
for arm, extra in (("stock", ["--n-cpu-moe", "20"]),
                   ("pooled", ["-ot", ot_string(POOLED)])):
    args = [CLI, "-m", MODEL, "-p", "Hello", "-n", "1", "-ngl", "99",
            "-c", "512", "-t", "8", "--temp", "0", "-v"] + extra
    r = subprocess.run(args, capture_output=True, text=True,
                       timeout=600, cwd=BIN_DIR, env=env)
    out = r.stdout + r.stderr
    ovr = [ln for ln in out.splitlines() if "overridden" in ln]
    probes = {}
    for probe in ("blk.0.ffn_gate_exps", "blk.29.ffn_gate_exps",
                  "blk.6.ffn_gate_exps", "blk.2.ffn_gate_exps"):
        hit = [ln for ln in ovr if probe in ln]
        probes[probe] = hit[0].strip()[-90:] if hit else None
    off = [ln.strip() for ln in out.splitlines() if "offload" in ln]
    result_line("probe", {"arm": arm, "exit": r.returncode,
                          "n_overridden_lines": len(ovr),
                          "probes": probes, "offload_lines": off[:3]})
print("=== HOT-EXPERT-LEG2-PROBE DONE (status=done) ===", flush=True)
