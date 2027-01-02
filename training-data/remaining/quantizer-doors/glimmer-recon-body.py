import json, os, shutil, struct, subprocess, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

def say(m): print(m, flush=True)

HF = r"D:\models\glimmer-1.5-hf"
try:
    cfg = json.load(open(os.path.join(HF, "config.json")))
    say("CONFIG " + json.dumps(cfg)[:1200])
except Exception as e:
    say(f"CONFIG ERROR {e!r}")
files = []
for n in sorted(os.listdir(HF)):
    p = os.path.join(HF, n)
    if os.path.isfile(p): files.append((n, os.path.getsize(p)))
say(f"HF_FILES {len(files)} total_gb={sum(s for _, s in files)/1e9:.2f} " +
    " ".join(f"{n}:{s/1e9:.2f}" for n, s in files[:30]))
du = shutil.disk_usage("D:\\")
say(f"D_FREE_GB {du.free/1e9:.1f} of {du.total/1e9:.1f}")

G = r"D:\models\llm\meta-models\Muse-Glimmer-1.5-30B-GGUF"
if os.path.isdir(G):
    say("GGUF_DIR " + " ".join(f"{n}:{os.path.getsize(os.path.join(G, n))/1e9:.2f}"
                               for n in sorted(os.listdir(G))))
else:
    say("GGUF_DIR missing")

hits = []
for root, dirs, fs in os.walk(r"D:\tools"):
    if "convert_hf_to_gguf.py" in fs:
        hits.append(os.path.join(root, "convert_hf_to_gguf.py"))
    if root.count("\\") > 5: dirs[:] = []
say(f"CONVERT_SCRIPT {hits[:5]}")

PY = r"~\AppData\Local\Programs\Python\Python312\python.exe"
try:
    p = subprocess.run([PY, "-c", "import torch, safetensors; print(torch.__version__)"],
                       capture_output=True, text=True, timeout=120)
    say(f"PY_TORCH rc={p.returncode} {(p.stdout + p.stderr).strip()[:200]}")
except Exception as e:
    say(f"PY_TORCH ERROR {e!r}")
say("=== GLIMMER RECON DONE (status=done) ===")
