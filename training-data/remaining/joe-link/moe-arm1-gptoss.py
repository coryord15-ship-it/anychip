# moe-arm1-gptoss.py -- MoE placement test, Arm 1 baseline, CONTROL
# article: gpt-oss-20B (MXFP4, ~12 GB) via LM Studio JIT load.
# OOM guard first: refuse to load if anything is already loaded.
# Fixed battery: code / math / story / chat, temp 0, ~300 tokens
# each. Reports load time and tok/s per prompt. ASCII only.
import json
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = "http://127.0.0.1:1298"
MODEL = "openai/gpt-oss-20b"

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
    d = call("/v1/models", timeout=30)
    return [m["id"] for m in d.get("data", [])]


print("=== pre-load state ===", flush=True)
try:
    state = call("/api/v0/models", timeout=30)
    loaded = [m["id"] for m in state
              if m.get("state") == "loaded"]
    print("loaded now:", loaded if loaded else "(none)", flush=True)
    if loaded:
        print("ABORT: something is already loaded (OOM guard).",
              flush=True)
        sys.exit(0)
except SystemExit:
    raise
except Exception as e:
    print(f"state check via /api/v0 failed ({e}); "
          f"continuing on /v1 list", flush=True)

print(f"\n=== JIT load {MODEL} (tiny chat call) ===", flush=True)
t0 = time.time()
r = call("/v1/chat/completions",
         {"model": MODEL,
          "messages": [{"role": "user", "content": "Say OK."}],
          "max_tokens": 4, "temperature": 0},
         timeout=900)
load_s = time.time() - t0
print(f"load + first tokens: {load_s:.1f}s", flush=True)

print("\n=== Arm 1 battery (LM Studio default placement) ===",
      flush=True)
results = []
for name, prompt in PROMPTS:
    t0 = time.time()
    r = call("/v1/chat/completions",
             {"model": MODEL,
              "messages": [{"role": "user", "content": prompt}],
              "max_tokens": 300, "temperature": 0},
             timeout=900)
    dt = time.time() - t0
    usage = r.get("usage", {})
    out_tok = usage.get("completion_tokens", 0)
    tps = out_tok / dt if dt > 0 else 0
    results.append((name, out_tok, dt, tps))
    print(f"{name}: {out_tok} tokens in {dt:.1f}s = {tps:.2f} tok/s",
          flush=True)

if results:
    avg = sum(x[3] for x in results) / len(results)
    print(f"\nMEAN: {avg:.2f} tok/s across {len(results)} prompts",
          flush=True)
print("ARM1-GPTOSS DONE", flush=True)
