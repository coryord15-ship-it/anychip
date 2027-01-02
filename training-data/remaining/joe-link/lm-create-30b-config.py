# lm-create-30b-config.py -- create the 30B's per-model load
# config (none exists) in LM Studio's own format, mirroring the
# 8B judge's file: context 16384, GPU offload ratio 0.7 (the
# model is 18.63 GB; the card has 16 GB; ratio 1.0 is what just
# died out-of-memory), 12 CPU threads, 1 session, no keep-alive.
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DIR = (r"~\.lmstudio\.internal"
       r"\user-concrete-model-default-config\lmstudio-community"
       r"\Qwen3-Coder-30B-A3B-Instruct-GGUF")
CFG = os.path.join(
    DIR, "Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf.json")

if os.path.exists(CFG):
    print("config already exists now; not overwriting:", flush=True)
    with open(CFG, "r", errors="replace") as f:
        print(f.read(), flush=True)
    sys.exit(0)

os.makedirs(DIR, exist_ok=True)
cfg = {
    "preset": "",
    "operation": {"fields": []},
    "load": {
        "fields": [
            {"key": "llm.load.contextLength", "value": 16384},
            {"key": "llm.load.llama.cpuThreadPoolSize",
             "value": 12},
            {"key": "llm.load.llama.acceleration.offloadRatio",
             "value": 0.7},
            {"key": "llm.load.numParallelSessions", "value": 1},
            {"key": "llm.load.llama.keepModelInMemory",
             "value": False},
        ]
    },
}
with open(CFG, "w") as f:
    json.dump(cfg, f, indent=2)
print(f"created: {CFG}", flush=True)
print(json.dumps(cfg, indent=2), flush=True)
print("CREATE DONE", flush=True)
