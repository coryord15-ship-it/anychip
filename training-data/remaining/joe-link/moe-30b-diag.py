# moe-30b-diag.py -- why did the 30B JIT load return HTTP 400?
# Prints the model's /api/v0 entry and the full error body.
import json
import sys
import urllib.error
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BASE = "http://127.0.0.1:1298"
MODEL = "qwen3-coder-30b-a3b-instruct"


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=30) as r:
        return json.loads(r.read().decode())


print("=== /api/v0 entry for the 30B ===", flush=True)


def walk(node, path="$"):
    if isinstance(node, dict):
        if node.get("id") == MODEL or \
                MODEL in str(node.get("id", "")):
            print(json.dumps(node, indent=1)[:2500], flush=True)
        for k, v in node.items():
            walk(v, path + "." + str(k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            walk(v, path + f"[{i}]")


try:
    walk(get("/api/v0/models"))
except Exception as e:
    print(f"<models fetch failed: {e}>", flush=True)

print("\n=== tiny chat call, full error body ===", flush=True)
payload = {"model": MODEL,
           "messages": [{"role": "user", "content": "Say OK."}],
           "max_tokens": 4, "temperature": 0}
req = urllib.request.Request(
    BASE + "/v1/chat/completions",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req, timeout=1200) as r:
        print("status", r.status, flush=True)
        print(r.read().decode()[:1500], flush=True)
except urllib.error.HTTPError as e:
    print(f"HTTP {e.code}", flush=True)
    try:
        print(e.read().decode()[:2500], flush=True)
    except Exception as e2:
        print(f"<body unreadable: {e2}>", flush=True)
except Exception as e:
    print(f"<{type(e).__name__}: {e}>", flush=True)
print("DIAG DONE", flush=True)
