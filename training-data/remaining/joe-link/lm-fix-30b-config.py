# lm-fix-30b-config.py -- repair the 30B's saved LM Studio load
# config: back it up, REMOVE the pinned GPU offload ratio (so
# LM Studio's own fit decides, the true Arm 1 default), and cap
# context length at 16384 if it is set larger. Prints before/after.
import json
import os
import shutil
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CFG = (r"~\.lmstudio\.internal"
       r"\user-concrete-model-default-config\lmstudio-community"
       r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
       r"\Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf.json")

if not os.path.exists(CFG):
    print(f"NOT FOUND at expected path: {CFG}", flush=True)
    base = (r"~\.lmstudio\.internal"
            r"\user-concrete-model-default-config\lmstudio-community")
    if os.path.isdir(base):
        for dirpath, _dn, fn in os.walk(base):
            for name in fn:
                print("   candidate: " +
                      os.path.join(dirpath, name), flush=True)
    sys.exit(0)

with open(CFG, "r", errors="replace") as f:
    original = f.read()
print("=== BEFORE ===", flush=True)
print(original, flush=True)

bak = CFG + ".bak-joe-20261128"
if not os.path.exists(bak):
    shutil.copy2(CFG, bak)
    print(f"backup written: {bak}", flush=True)

cfg = json.loads(original)
fields = cfg.get("load", {}).get("fields", [])
new_fields = []
for field in fields:
    key = field.get("key", "")
    if key == "llm.load.llama.acceleration.offloadRatio":
        print(f"REMOVING pinned offloadRatio "
              f"(was {field.get('value')})", flush=True)
        continue
    if key == "llm.load.contextLength" and \
            isinstance(field.get("value"), (int, float)) and \
            field["value"] > 16384:
        print(f"contextLength {field['value']} -> 16384",
              flush=True)
        field["value"] = 16384
    new_fields.append(field)
cfg["load"]["fields"] = new_fields

with open(CFG, "w") as f:
    json.dump(cfg, f, indent=2)
print("\n=== AFTER ===", flush=True)
print(json.dumps(cfg, indent=2), flush=True)
print("CONFIG FIX DONE", flush=True)
