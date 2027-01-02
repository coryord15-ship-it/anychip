#!/usr/bin/env python3
"""Build the two deploy job bodies for the #193658 Windows verification.

deploy1: patched runtime files -> D:\\tools\\fix193658\\patched\\
deploy2: repo test files       -> D:\\tools\\fix193658\\
Each job writes the files, verifies size + sha256, prints RESULT lines.
"""
import base64
import hashlib
import os

SRC = os.path.expanduser("~/workspace/contribution-scout-20261227/fix193658/patched")
OUT = os.path.dirname(os.path.abspath(__file__))

TEMPLATE = '''import base64, hashlib, os
FILES = {files!r}
for dest, b64, want_sha, want_size in FILES:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    data = base64.b64decode(b64)
    with open(dest, "wb") as f:
        f.write(data)
    got_sha = hashlib.sha256(data).hexdigest()
    ok = (got_sha == want_sha) and (len(data) == want_size)
    print("RESULT", dest, len(data), got_sha[:16], "OK" if ok else "MISMATCH", flush=True)
print("=== {banner} DONE (status=done) ===", flush=True)
'''


def entry(src_name, dest):
    path = os.path.join(SRC, src_name)
    with open(path, "rb") as f:
        data = f.read()
    return (dest, base64.b64encode(data).decode(),
            hashlib.sha256(data).hexdigest(), len(data))


jobs = {
    "deploy1_body.py": (
        "FIX193658 DEPLOY1",
        [
            entry("coordinate_descent_tuner.py",
                  r"D:\tools\fix193658\patched\coordinate_descent_tuner.py"),
            entry("benchmarking.py",
                  r"D:\tools\fix193658\patched\benchmarking.py"),
        ],
    ),
    "deploy2_body.py": (
        "FIX193658 DEPLOY2",
        [
            entry("test_coordinate_descent_tuner.py",
                  r"D:\tools\fix193658\test_coordinate_descent_tuner.py"),
            entry("test_benchmarking.py",
                  r"D:\tools\fix193658\test_benchmarking.py"),
        ],
    ),
}

for fname, (banner, files) in jobs.items():
    body = TEMPLATE.format(files=files, banner=banner)
    with open(os.path.join(OUT, fname), "w") as f:
        f.write(body)
    print(fname, len(body), "bytes")
