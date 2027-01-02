# lm-read-presets.py -- read the two LM Studio presets, the 8B's
# saved config, and any load/gpu leaves in settings.json.
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = r"~\.lmstudio"


def show(path):
    print(f"=== {path} ===", flush=True)
    try:
        with open(path, "r", errors="replace") as f:
            print(f.read()[:3000], flush=True)
    except OSError as e:
        print(f"<{e}>", flush=True)
    print(flush=True)


show(os.path.join(ROOT, "config-presets", "cod.preset.json"))
show(os.path.join(ROOT, "config-presets", "Codeing.preset.json"))
show(os.path.join(
    ROOT, ".internal", "user-concrete-model-default-config",
    "lmstudio-community", "Qwen3-VL-8B-Instruct-GGUF",
    "Qwen3-VL-8B-Instruct-Q4_K_M.gguf.json"))

print("=== settings.json: load/gpu/llama leaves ===", flush=True)
try:
    with open(os.path.join(ROOT, "settings.json"),
              "r", errors="replace") as f:
        settings = json.load(f)

    def walk(node, path="$"):
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, path + "." + str(k))
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, path + f"[{i}]")
        else:
            low = path.lower()
            if any(k in low for k in ("load", "gpu", "llama",
                                      "offload", "preset")):
                print(f"   {path} = {node!r}", flush=True)

    walk(settings)
except Exception as e:
    print(f"<{e}>", flush=True)
print("PRESETS DONE", flush=True)
