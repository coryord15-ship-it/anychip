#!/usr/bin/env python3
# joe_link.py — Joe-side client for the Joe Link agent on Cory's PC.
#
# Usage:
#   joe_link.py ping
#   joe_link.py submit <file.py> [--name NAME] [--timeout S] [--gpu]
#   joe_link.py status <job-id>
#   joe_link.py kill <job-id>
#   joe_link.py clear
#
# Config: config.json beside this file:
#   {"base": "http://<tailscale-ip>:8799", "token": "..."}
# The token is read from the agent's token.txt (synced via Dropbox
# from the PC's joe-link folder) when config.json has no token.
# Requests to the PC go through the Tailscale proxy, same road as
# the LM Studio calls: HTTPS_PROXY rewritten to port 3130.

import json
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(HERE, "config.json")


def load_config():
    cfg = {"base": "http://<tailscale-ip>:8799", "token": None}
    if os.path.exists(CONFIG):
        with open(CONFIG) as f:
            cfg.update(json.load(f))
    if not cfg.get("token"):
        local_token = os.path.join(HERE, "token.txt")
        if os.path.exists(local_token):
            with open(local_token) as f:
                cfg["token"] = f.read().strip()
    return cfg


def opener():
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get(
        "https_proxy") or ""
    if proxy:
        proxy = proxy.rsplit(":", 1)[0] + ":3130"
        return urllib.request.build_opener(
            urllib.request.ProxyHandler(
                {"http": proxy, "https": proxy}))
    return urllib.request.build_opener()


def call(method, path, body=None, timeout=30):
    cfg = load_config()
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        cfg["base"] + path, data=data, method=method,
        headers={"Content-Type": "application/json",
                 "X-Joe-Token": cfg.get("token") or ""})
    with opener().open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    cmd = argv[1]
    if cmd == "ping":
        print(json.dumps(call("GET", "/status"), indent=1))
    elif cmd == "submit":
        path = argv[2]
        name = os.path.splitext(os.path.basename(path))[0]
        timeout_s, gpu = 1800, False
        args = argv[3:]
        for i, a in enumerate(args):
            if a == "--name":
                name = args[i + 1]
            elif a == "--timeout":
                timeout_s = int(args[i + 1])
            elif a == "--gpu":
                gpu = True
        with open(path) as f:
            code = f.read()
        r = call("POST", "/jobs",
                 {"name": name, "code": code,
                  "timeout_s": timeout_s, "gpu": gpu})
        print(json.dumps(r))
    elif cmd == "status":
        print(json.dumps(call("GET", f"/jobs/{argv[2]}"), indent=1))
    elif cmd == "kill":
        print(json.dumps(call("POST", f"/jobs/{argv[2]}/kill", {})))
    elif cmd == "clear":
        print(json.dumps(call("POST", "/queue/clear", {})))
    else:
        print(f"unknown command: {cmd}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
