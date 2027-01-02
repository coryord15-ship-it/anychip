# lm-set-ratio -- set the 30B config's offloadRatio to RATIO.
import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
RATIO = 0.85
CFG = (r"~\.lmstudio\.internal"
       r"\user-concrete-model-default-config\lmstudio-community"
       r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
       r"\Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf.json")

with open(CFG) as f:
    cfg = json.load(f)
for field in cfg["load"]["fields"]:
    if field["key"] == "llm.load.llama.acceleration.offloadRatio":
        print(f"offloadRatio {field['value']} -> {RATIO}",
              flush=True)
        field["value"] = RATIO
with open(CFG, "w") as f:
    json.dump(cfg, f, indent=2)
print("SET DONE", flush=True)
