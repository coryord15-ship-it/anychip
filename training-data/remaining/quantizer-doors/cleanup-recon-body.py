CONFIG = __CFG__  # fill_submit placeholder (unused)
import json, os, shutil, subprocess, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

def say(m): print(m, flush=True)

for drv in ["C:\\", "D:\\"]:
    try:
        du = shutil.disk_usage(drv)
        say(f"DISK {drv} free_gb={du.free/1e9:.1f} total_gb={du.total/1e9:.1f}")
    except Exception as e:
        say(f"DISK {drv} ERROR {e!r}")

CANDIDATES = [r"D:\auth-work", r"D:\YourProject", r"D:\videogen",
              r"D:\strata-test-20261220", r"D:\sp-ai", r"C:\sp-ai",
              r"D:\tools\pr17735-run", r"C:\pinokio", r"D:\models\work\loyal-6gb"]
KEEPERS = [r"D:\models\work\auth-phase2", r"D:\models\llm", r"D:\our-exl3", r"D:\Joe"]

def dir_size(p):
    tot = 0
    for root, dirs, fs in os.walk(p):
        for f in fs:
            try: tot += os.path.getsize(os.path.join(root, f))
            except OSError: pass
    return tot

for p in CANDIDATES:
    if os.path.isdir(p):
        say(f"CANDIDATE {p} gb={dir_size(p)/1e9:.2f} top={sorted(os.listdir(p))[:8]}")
    else:
        say(f"CANDIDATE {p} MISSING")
for p in KEEPERS:
    say(f"KEEPER {p} exists={os.path.isdir(p)}")

# Pointer checks: nothing live may point into a candidate folder.
for pf in [r"D:\Dropbox\Dropbox\joe-link\job-python.txt", r"D:\tools\qtip-launch.bat"]:
    try:
        say(f"POINTER_FILE {pf}: {open(pf, encoding='utf-8', errors='replace').read()[:400]!r}")
    except Exception as e:
        say(f"POINTER_FILE {pf} ERROR {e!r}")
needles = ["auth-work", "YourProject", "videogen", "strata-test", "sp-ai", "pinokio", "pr17735-run", "loyal-6gb"]
hits = []
for root, dirs, fs in os.walk(r"D:\tools"):
    for f in fs:
        if f.lower().endswith((".bat", ".txt", ".json", ".py")):
            p = os.path.join(root, f)
            try:
                t = open(p, encoding="utf-8", errors="replace").read()
                for n in needles:
                    if n in t: hits.append((p, n))
            except OSError: pass
    if root.count("\\") > 4: dirs[:] = []
say(f"POINTER_HITS {hits[:20]}")

# Glimmer recon essentials (rides along).
HF = r"D:\models\glimmer-1.5-hf"
try:
    cfg = json.load(open(os.path.join(HF, "config.json")))
    say("GLIMMER_CONFIG " + json.dumps(cfg)[:1000])
except Exception as e:
    say(f"GLIMMER_CONFIG ERROR {e!r}")
conv = []
for root, dirs, fs in os.walk(r"D:\tools"):
    if "convert_hf_to_gguf.py" in fs: conv.append(os.path.join(root, "convert_hf_to_gguf.py"))
    if root.count("\\") > 5: dirs[:] = []
say(f"CONVERT_SCRIPT {conv[:5]}")
say("=== CLEANUP+GLIMMER RECON DONE (status=done) ===")
