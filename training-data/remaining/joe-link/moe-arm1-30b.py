# moe-arm1-30b.py -- MoE placement test, Arm 1 baseline, PRIMARY
# article: Qwen3-Coder-30B-A3B (Q4_K_M, 18.63 GB, 128 experts).
# Runs ONLY into a verified-empty LM Studio (hard OOM guard).
# Same battery/settings as the gpt-oss control for comparability.
# ASCII only.
import json
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = "http://127.0.0.1:1298"
MODEL = "qwen3-coder-30b-a3b-instruct"

PROMPTS = [
    ("code",
     "Write a Python function that implements a binary search tree "
     "with insert, delete, and in-order traversal. Include "
     "docstrings and example usage."),
    ("math",
     "Prove that the sum of the first n odd numbers equals n "
     "squared, then compute the sum of the first 500 odd numbers "
     "step by step."),
    ("story",
     "Write the opening of a fantasy story about a lighthouse "
     "keeper who finds a door in the sea caves below the "
     "lighthouse."),
    ("chat",
     "Explain how to change a bicycle tire, then give tips for "
     "avoiding flat tires in the future."),
]


def call(path, payload=None, timeout=600):
    url = BASE + path
    if payload is None:
        req = urllib.request.Request(url)
    else:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def loaded_models():
    """Walk the /api/v0/models JSON recursively; collect every
    dict that carries both an id and a state of 'loaded'."""
    found = []

    def walk(node):
        if isinstance(node, dict):
            if node.get("state") == "loaded" and "id" in node:
                found.append(node["id"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(call("/api/v0/models", timeout=30))
    return found


print("=== OOM guard: pre-load state ===", flush=True)
loaded = loaded_models()
print("loaded now:", loaded if loaded else "(none)", flush=True)
if loaded:
    print("ABORT: machine not empty; refusing to stack the 30B.",
          flush=True)
    sys.exit(0)

print(f"\n=== JIT load {MODEL} (tiny chat call) ===", flush=True)
t0 = time.time()
call("/v1/chat/completions",
     {"model": MODEL,
      "messages": [{"role": "user", "content": "Say OK."}],
      "max_tokens": 4, "temperature": 0},
     timeout=1200)
print(f"load + first tokens: {time.time() - t0:.1f}s", flush=True)
print("loaded after:", loaded_models(), flush=True)

print("\n=== Arm 1 battery (LM Studio default placement) ===",
      flush=True)
results = []
for name, prompt in PROMPTS:
    t0 = time.time()
    r = call("/v1/chat/completions",
             {"model": MODEL,
              "messages": [{"role": "user", "content": prompt}],
              "max_tokens": 300, "temperature": 0},
             timeout=1200)
    dt = time.time() - t0
    out_tok = r.get("usage", {}).get("completion_tokens", 0)
    tps = out_tok / dt if dt > 0 else 0
    results.append((name, out_tok, dt, tps))
    print(f"{name}: {out_tok} tokens in {dt:.1f}s = {tps:.2f} tok/s",
          flush=True)

if results:
    avg = sum(x[3] for x in results) / len(results)
    print(f"\nMEAN: {avg:.2f} tok/s across {len(results)} prompts",
          flush=True)
print("ARM1-30B DONE", flush=True)
