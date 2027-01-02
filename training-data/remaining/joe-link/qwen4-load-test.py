#!/usr/bin/env python3
# qwen4-load-test.py -- Joe Link job (runs on Cory's PC)
# The Qwen4-35B-A3B test Cory ordered: load the downloaded model in
# LM Studio at 16384 context, run one chat completion, unload.
# Talks to LM Studio on localhost (the tailnet API path is dropping
# requests tonight; localhost is proven). Aborts if any model is
# already loaded. Always unloads what it loaded, even on failure.
# No deletes, no downloads. Stdlib only.

import json
import sys
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:1298"
CTX = 16384
PROMPT = "Reply with exactly: QWEN4 OK"


def out(msg):
    print(msg, flush=True)


def call(method, path, body=None, timeout=60):
    url = BASE + path
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers,
                                 method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def loaded_ids():
    _s, text = call("GET", "/api/v0/models", timeout=30)
    data = json.loads(text)
    return [m["id"] for m in data.get("data", [])
            if m.get("state") == "loaded"]


def find_qwen4():
    _s, text = call("GET", "/api/v1/models", timeout=60)
    data = json.loads(text)
    for m in data.get("models", []):
        if "qwen4" in (m.get("key") or "").lower():
            return m
    return None


def instance_id(key):
    _s, text = call("GET", "/api/v1/models", timeout=60)
    data = json.loads(text)
    for m in data.get("models", []):
        if m.get("key") == key:
            inst = m.get("loaded_instances") or []
            if inst:
                return inst[0].get("id")
    return None


def main():
    out("=== QWEN4 LOAD TEST ===")
    loaded = loaded_ids()
    if loaded:
        out("VERDICT: ABORTED_MODELS_LOADED %s" % (loaded,))
        return 1
    out("preflight ok: nothing loaded")

    entry = find_qwen4()
    if not entry:
        out("VERDICT: FAIL_MODEL_NOT_REGISTERED")
        return 1
    key = entry.get("key")
    out("key: %s" % key)
    out("display: %s" % entry.get("display_name"))
    out("size GB: %.2f" % ((entry.get("size_bytes") or 0) / 1e9))
    out("arch: %s" % entry.get("architecture"))
    out("capabilities: %s" % json.dumps(entry.get("capabilities")))

    did_load = False
    try:
        out("loading at context %d ..." % CTX)
        status, text = call("POST", "/api/v1/models/load",
                            {"model": key, "context_length": CTX,
                             "echo_load_config": True},
                            timeout=1200)
        out("load HTTP %s" % status)
        out("load reply: %s" % text[:1500])
        if status != 200:
            out("VERDICT: FAIL_LOAD")
            return 1
        did_load = True

        out("asking: %s" % PROMPT)
        status, text = call(
            "POST", "/v1/chat/completions",
            {"model": key,
             "messages": [{"role": "user", "content": PROMPT}],
             "max_tokens": 200, "temperature": 0},
            timeout=600)
        out("chat HTTP %s" % status)
        out("chat reply: %s" % text[:1500])
        if status != 200:
            out("VERDICT: FAIL_CHAT")
            return 1
        try:
            reply = json.loads(text)["choices"][0]["message"]
            content = (reply.get("content") or "").strip()
        except Exception as e:
            content = ""
            out("chat parse error: %r" % (e,))
        out("model said: %r" % content)
        if "QWEN4 OK" in content:
            out("VERDICT: LOAD_OK")
            return 0
        out("VERDICT: FAIL_WRONG_REPLY")
        return 1
    finally:
        if did_load:
            iid = instance_id(key)
            if iid:
                status, text = call("POST", "/api/v1/models/unload",
                                    {"instance_id": iid}, timeout=120)
                out("unload HTTP %s: %s" % (status, text[:300]))
            else:
                out("unload skipped: no instance id found")


if __name__ == "__main__":
    sys.exit(main())
