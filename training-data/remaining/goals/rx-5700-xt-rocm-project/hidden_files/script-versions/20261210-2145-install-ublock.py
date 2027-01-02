#!/usr/bin/env python3
"""Install uBlock Origin into the Linux (snap) Firefox profile: download
the official XPI from Mozilla Add-ons, verify its manifest ID, and drop
it into the profile's extensions folder as uBlock0@raymondhill.net.xpi.
Firefox picks it up on next start (may show a one-click enable prompt).
"""
import subprocess, glob, os, json, zipfile, hashlib

def run(cmd, timeout=180):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -99, f"HANG after {timeout}s"

profs = sorted(glob.glob(os.path.expanduser("~/snap/firefox/common/.mozilla/firefox/*.default")))
print("PROFILES:", profs, flush=True)
assert profs, "no snap firefox profile"
prof = profs[0]
extdir = os.path.join(prof, "extensions")
os.makedirs(extdir, exist_ok=True)
dest = os.path.join(extdir, "uBlock0@raymondhill.net.xpi")
tmp = "/tmp/ubo-latest.xpi"

rc, out = run(f"curl -sL -o {tmp} 'https://addons.mozilla.org/firefox/downloads/latest/ublock-origin/latest.xpi' && ls -la {tmp}")
print(out, flush=True)
assert os.path.exists(tmp) and os.path.getsize(tmp) > 100000, "download too small"

z = zipfile.ZipFile(tmp)
man = json.loads(z.read("manifest.json"))
gid = (man.get("browser_specific_settings", {}).get("gecko", {}) or {}).get("id") \
    or (man.get("applications", {}).get("gecko", {}) or {}).get("id")
print("MANIFEST name:", man.get("name"), "version:", man.get("version"), "gecko id:", gid, flush=True)
assert gid == "uBlock0@raymondhill.net", f"unexpected extension id {gid}"

import shutil
shutil.copy(tmp, dest)
h = hashlib.sha256(open(dest, "rb").read()).hexdigest()
print("INSTALLED:", dest, os.path.getsize(dest), "bytes sha256:", h[:16], flush=True)
rc, out = run("pgrep -a firefox || echo not-running")
print("FIREFOX:", out, flush=True)
print("DONE_INSTALL_UBLOCK", flush=True)
