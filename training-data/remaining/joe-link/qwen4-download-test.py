#!/usr/bin/env python3
# qwen4-download-test.py -- Joe Link job (runs on Cory's PC)
# Phase 2 of the Qwen4 install: download Qwen4-35B-A3B (Unsloth UD-Q4_K_M)
# into LM Studio, verify it registers, test-load it at 16K context,
# run one tiny chat completion, then unload it.
# Hard preflights:
#   - refuses to run if ANY model is currently loaded (preload OOM rule)
#   - refuses to download with < 55 GB free on the models drive
# Worst-case runtime ~6800s, inside the 7200s agent cap.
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

GET_URL = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF@UD-Q4_K_M"


def out(msg):
    print(msg, flush=True)


def run_stream(cmd, timeout):
    """Run a command, echo output live, enforce a wall-clock timeout."""
    out("+ " + " ".join(cmd))
    try:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True,
                             bufsize=1)
    except Exception as e:
        out("  ERROR: %r" % (e,))
        return -2

    def pump():
        try:
            for line in p.stdout:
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
    out("=== QWEN4 DOWNLOAD + TEST ===")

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
        # --- download (single attempt; no fallback inside this job) ---
        rc = run_stream([LMS, "get", GET_URL, "--gguf", "--yes"],
                        timeout=5700)
        if rc != 0:
            out("VERDICT: DOWNLOAD_FAILED rc=%d" % rc)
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
    rc = run_stream([LMS, "load", key, "-c", "16384", "--gpu", "0.6",
                     "-y"], timeout=600)
    if rc != 0:
        # A partial load can linger; try to unload before leaving.
        run_stream([LMS, "unload", key], timeout=120)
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

    # --- unload, leave the library tidy ---
    run_stream([LMS, "unload", key], timeout=120)

    if ok:
        out("VERDICT: QWEN4_READY key=%s" % key)
        return 0
    out("VERDICT: LOADED_BUT_CHAT_UNCONFIRMED key=%s" % key)
    return 1


if __name__ == "__main__":
    sys.exit(main())
