"""Load the UNCENSORED Qwen4 build in Unsloth Studio via the loopback API
(keyless on the PC itself) and prove it answers. Cory approved this load
(Dec 7, 9:56 PM, "Load it your way, through Joe Link") so Joe can benchmark
it through the direct API on port 1615. Prints stats only, never raw model
text. Read-only toward the filesystem; the only effect is the model load
Cory ordered."""
import json
import time
import urllib.request

MODEL = "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/qwen4-35b-a3b-uncensored"
URL = "http://127.0.0.1:8888/v1/chat/completions"


def main():
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Reply with exactly one word: ready"}],
        "max_tokens": 1024,
    }
    req = urllib.request.Request(
        URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=1500) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
        ch = (data.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        usage = data.get("usage") or {}
        print(json.dumps({
            "ok": True,
            "elapsed_s": round(time.time() - t0, 1),
            "finish_reason": ch.get("finish_reason"),
            "answer_chars": len(msg.get("content") or ""),
            "completion_tokens": usage.get("completion_tokens"),
        }))
    except Exception as e:  # noqa: BLE001
        print(json.dumps({
            "ok": False,
            "elapsed_s": round(time.time() - t0, 1),
            "error": str(e)[:200],
        }))


if __name__ == "__main__":
    main()
