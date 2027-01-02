import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import os, subprocess, time, json, re
try:
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
except Exception:
    pass

CONFIG = __CFG__  # {runs: [{label, model}], text_b64, bin_dir, outdir}
import base64
OUT = CONFIG["outdir"]
os.makedirs(OUT, exist_ok=True)
txt_path = os.path.join(OUT, "ppl-text.txt")
with open(txt_path, "wb") as f:
    f.write(base64.b64decode(CONFIG["text_b64"]))

def say(m): print(m, flush=True)

results = {}
for run in CONFIG["runs"]:
    label, model = run["label"], run["model"]
    exe = os.path.join(CONFIG["bin_dir"], "llama-perplexity.exe")
    cmd = [exe, "-m", model, "-f", txt_path, "-c", str(CONFIG.get("ctx", 2048)), "-ngl", "99",
           "--n-cpu-moe", "41", "--flash-attn", "on"]
    env = dict(os.environ); env["GGML_VK_VISIBLE_DEVICES"] = "0"; env["TENSILE_AUTO_GSU_ALGO"] = "1"
    say(f"PPL START {label}: {' '.join(cmd)}")
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=6600)
    tail = (p.stdout + "\n" + p.stderr)[-4000:]
    open(os.path.join(OUT, f"ppl-{label}.log"), "w", encoding="utf-8").write(tail)
    m = re.findall(r"Final estimate: PPL = ([0-9.]+)", tail)
    ppl = float(m[-1]) if m else None
    results[label] = {"ppl": ppl, "seconds": round(time.time() - t0), "rc": p.returncode}
    say(f"PPL {label}: {ppl} ({time.time()-t0:.0f}s, rc={p.returncode})")
json.dump(results, open(os.path.join(OUT, "ppl-results.json"), "w"), indent=1)
say("=== DOORS PPL DONE (status=done) ===")
