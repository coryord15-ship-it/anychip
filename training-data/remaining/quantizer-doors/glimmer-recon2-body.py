import os, glob, json, subprocess, sys

CONFIG = __CFG__  # fill_submit placeholder (unused)

print("PYTHON", sys.executable, sys.version.split()[0], flush=True)
try:
    import torch
    print("TORCH", torch.__version__, flush=True)
except Exception as e:
    print("TORCH MISSING", e, flush=True)
try:
    import safetensors
    print("SAFETENSORS ok", flush=True)
except Exception as e:
    print("SAFETENSORS MISSING", e, flush=True)

HF = r"D:\models\glimmer-1.5-hf"
tot = 0
for f in sorted(os.listdir(HF)):
    p = os.path.join(HF, f)
    if os.path.isfile(p):
        tot += os.path.getsize(p)
        print("HF_FILE", f, os.path.getsize(p), flush=True)
print("HF_TOTAL", tot, flush=True)

TREES = [r"D:\tools\bisect30039\src", r"D:\tools\llama-28867\src", r"D:\tools\llama-loyal",
         r"D:\tools\llamacpp-vulkan-current"]
for t in TREES:
    conv = os.path.join(t, "convert_hf_to_gguf.py")
    print("TREE", t, "convert_exists=", os.path.exists(conv), flush=True)
    if os.path.exists(conv):
        try:
            txt = open(conv, encoding="utf-8", errors="ignore").read()
            print("  GLIMMER_IN_CONVERT", ("glimmer" in txt.lower()), flush=True)
        except Exception as e:
            print("  READ_ERR", e, flush=True)
    # modular registry (newer llama.cpp keeps model classes under gguf-py or models/)
    for sub in ("gguf-py", "models"):
        hits = []
        for p in glob.glob(os.path.join(t, sub, "**", "*.py"), recursive=True):
            try:
                if "glimmer" in open(p, encoding="utf-8", errors="ignore").read().lower():
                    hits.append(os.path.relpath(p, t))
            except Exception:
                pass
        if hits:
            print("  GLIMMER_FILES", sub, hits[:6], flush=True)
    for exe in ("llama-quantize.exe", "llama-server.exe", "llama-perplexity.exe"):
        found = glob.glob(os.path.join(t, "**", exe), recursive=True)
        if found:
            print("  EXE", exe, found[0], flush=True)

D3 = r"D:\our-exl3\doors"
if os.path.isdir(D3):
    print("DOORS_DIR", sorted(os.listdir(D3))[:40], flush=True)
    for p in glob.glob(os.path.join(D3, "**", "doors_lib.py"), recursive=True):
        print("DOORS_LIB", p, flush=True)
import shutil
t, u, f = shutil.disk_usage("D:\\")
print("D_FREE_GB", round(f / 1e9, 1), flush=True)
print("=== GLIMMER RECON DONE ===", flush=True)
