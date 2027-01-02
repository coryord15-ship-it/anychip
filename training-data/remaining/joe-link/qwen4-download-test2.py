#!/usr/bin/env python3
# qwen4-download-test2.py -- Joe Link job (runs on Cory's PC)
# Retry of the Qwen4 download after v1 failed in 1 second with no
# readable error. This version:
#   - prints `lms get --help` first (learn this build's real syntax)
#   - captures stderr separately and prints the raw tail of both streams
#   - tries up to 3 `lms get` argument forms, fast failures are cheap;
#     a shared deadline keeps the whole job inside the 7200s agent cap
#   - same hard preflights: nothing loaded, >= 55 GB free
#   - on success: verify registration, test-load at 16K, one chat, unload
# No deletes. Stdlib only.

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

HOME = os.path.expanduser("~")
LMS = os.path.join(HOME, ".lmstudio", "bin", "lms.exe")
MODELS_DIR = os.path.join(HOME, ".lmstudio", "models")
API_V0 = "http://127.0.0.1:1298/api/v0/models"
API_V1 = "http://127.0.0.1:1298/api/v1/models"
CHAT = "http://127.0.0.1:1298/v1/chat/completions"
NEED_FREE_GB = 55.0
JOB_START = time.time()
JOB_BUDGET = 6600  # seconds, all phases share this

ATTEMPTS = [
    ["get", "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF@UD-Q4_K_M",
     "--gguf", "--yes"],
    ["get", "unsloth/Qwen4-35B-A3B-GGUF@UD-Q4_K_M", "--gguf", "--yes"],
    ["get", "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF",
     "--gguf", "--yes"],
]


def out(msg):
    print(msg, flush=True)


def remaining():
    return max(60, int(JOB_BUDGET - (time.time() - JOB_START)))


def run_capture(args, timeout, label):
    """Run a command with stderr kept separate; echo stdout lines live;
    at the end print the raw tail of stderr and of stdout so UI escape
    codes cannot hide the real error text."""
    out("+ lms " + " ".join(args) + "   [%s]" % label)
    try:
        p = subprocess.Popen([LMS] + args, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, bufsize=1)
    except Exception as e:
        out("  ERROR: %r" % (e,))
        return -2
    tail = []

    def pump():
        try:
            for line in p.stdout:
                tail.append(line.rstrip())
                if len(tail) > 40:
                    tail.pop(0)
                out("  " + line.rstrip())
        except Exception:
            pass

    t = threading.Thread(target=pump, daemon=True)
    t.start()
    try:
        rc = p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        try:
            p.wait(timeout=30)
        except Exception:
            pass
        out("  TIMEOUT after %ds -- killed" % timeout)
        return -1
    t.join(timeout=5)
    try:
        err = p.stderr.read() or ""
    except Exception:
        err = ""
    if err.strip():
        out("  --- stderr tail (raw) ---")
        out("  " + repr(err[-1500:]))
    return rc


def api_get(url, timeout=15):
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def find_qwen4():
    try:
        data = api_get(API_V1)
    except Exception as e:
        out("api v1 list failed: %r" % (e,))
        return None
    for m in data.get("models", []):
        key = (m.get("key") or "")
        if "qwen4" in key.lower():
            return m
    return None


def main():
    out("=== QWEN4 DOWNLOAD + TEST (v2) ===")

    # --- this build's own syntax, from its own mouth ---
    run_capture(["get", "--help"], 60, "help")
    run_capture(["--version"], 60, "version")

    # --- preflight: server up and NOTHING loaded ---
    try:
        v0 = api_get(API_V0)
        loaded = [m["id"] for m in v0.get("data", [])
                  if m.get("state") == "loaded"]
    except Exception as e:
        out("VERDICT: BLOCKED_SERVER_DOWN (%r)" % (e,))
        return 1
    if loaded:
        out("VERDICT: BLOCKED_LOADED %s" % (loaded,))
        return 1
    out("server up; nothing loaded")

    # --- preflight: disk space ---
    drive = os.path.splitdrive(MODELS_DIR)[0] + "\\"
    free_gb = shutil.disk_usage(drive).free / 1e9
    out("models drive %s free: %.1f GB (need %.0f)"
        % (drive, free_gb, NEED_FREE_GB))
    if free_gb < NEED_FREE_GB:
        out("VERDICT: BLOCKED_SPACE")
        return 1

    existing = find_qwen4()
    if existing:
        out("Qwen4 already in library: %s" % existing.get("key"))
    else:
        # --- download attempts; stop at first success ---
        got = False
        for i, args in enumerate(ATTEMPTS):
            t0 = time.time()
            rc = run_capture(args, remaining(), "attempt %d" % (i + 1))
            dt = time.time() - t0
            out("attempt %d rc=%d after %.0fs" % (i + 1, rc, dt))
            if rc == 0:
                got = True
                break
            if dt > 300:
                # It ran a long time then failed -- do not burn the
                # budget on more forms.
                break
        if not got:
            out("VERDICT: DOWNLOAD_FAILED")
            return 1
        existing = find_qwen4()
        if not existing:
            out("VERDICT: DOWNLOADED_BUT_NOT_REGISTERED")
            return 1

    key = existing.get("key")
    out("registered: key=%s arch=%s quant=%s size=%.1f GB vision=%s"
        % (key, existing.get("architecture"),
           (existing.get("quantization") or {}).get("name"),
           (existing.get("size_bytes") or 0) / 1e9,
           (existing.get("capabilities") or {}).get("vision")))

    # --- test load at 16K, partial GPU offload for safety ---
    rc = run_capture(["load", key, "-c", "16384", "--gpu", "0.6", "-y"],
                     min(600, remaining()), "load")
    if rc != 0:
        run_capture(["unload", key], 120, "unload-after-failed-load")
        out("VERDICT: LOAD_FAILED rc=%d (runtime may need the update)"
            % rc)
        return 1

    # --- one tiny chat completion ---
    body = json.dumps({
        "model": key,
        "messages": [{"role": "user",
                      "content": "Reply with exactly: QWEN4 OK"}],
        "max_tokens": 200,
        "temperature": 0,
    }).encode()
    req = urllib.request.Request(CHAT, data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            resp = json.loads(r.read().decode("utf-8", "replace"))
        dt = time.time() - t0
        msg = (resp.get("choices") or [{}])[0].get("message") or {}
        content = (msg.get("content") or "").strip()
        out("chat reply in %.1fs: %r" % (dt, content[:200]))
        ok = "QWEN4 OK" in content
    except Exception as e:
        out("chat test failed: %r" % (e,))
        ok = False

    run_capture(["unload", key], 120, "unload")

    if ok:
        out("VERDICT: QWEN4_READY key=%s" % key)
        return 0
    out("VERDICT: LOADED_BUT_CHAT_UNCONFIRMED key=%s" % key)
    return 1


if __name__ == "__main__":
    sys.exit(main())
