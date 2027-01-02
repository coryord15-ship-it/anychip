#!/usr/bin/env python3
"""Linux job 1: GPU/driver inventory + Firefox startup pages (Joe Link watch + muse.ai).
No sudo. Read-only except: writes user.js into an EXISTING Firefox profile."""
import glob
import json
import os
import subprocess

WATCH = "http://<tailscale-ip>:8799/watch"
PAGES = WATCH + "|https://muse.ai"


def run(cmd, timeout=30):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout + p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"


print("=== SYSTEM ===")
print(run("uname -a; lsb_release -d 2>/dev/null; df -h / | tail -1"))
print("=== GPU PCI ===")
print(run("lspci | grep -iE 'vga|3d|display'"))
print("=== AMDGPU ===")
print(run("lsmod | grep -i amdgpu; ls /dev/dri/ 2>/dev/null; ls -la /dev/kfd 2>/dev/null || echo 'no /dev/kfd'"))
print("=== GROUPS ===")
print(run("id"))
print("=== ROCM PRESENCE ===")
print(run("which rocminfo rocm-smi amdgpu-install 2>/dev/null; dpkg -l 2>/dev/null | grep -iE 'rocm|amdgpu-install' | head -8; echo ---; ls /opt 2>/dev/null"))
print("=== VENV ===")
print(run("~/gpu-venv/bin/pip list 2>/dev/null | head -20"))
print("=== FIREFOX ===")
cands = []
for base in ("~/.mozilla/firefox", "~/snap/firefox/common/.mozilla/firefox"):
    b = os.path.expanduser(base)
    if os.path.isdir(b):
        cands += [d for d in glob.glob(os.path.join(b, "*.default*")) if os.path.isdir(d)]
        ini = os.path.join(b, "profiles.ini")
        if os.path.exists(ini):
            print("profiles.ini at", b)
print("profiles found:", cands if cands else "NONE")
for prof in cands:
    uj = os.path.join(prof, "user.js")
    lines = [
        'user_pref("browser.startup.page", 1);',
        f'user_pref("browser.startup.homepage", "{PAGES}");',
    ]
    existing = ""
    if os.path.exists(uj):
        with open(uj) as f:
            existing = f.read()
    kept = [l for l in existing.splitlines()
            if "browser.startup.page" not in l and "browser.startup.homepage" not in l]
    with open(uj, "w") as f:
        f.write("\n".join(kept + lines) + "\n")
    print("user.js written:", uj)
print("DONE")
