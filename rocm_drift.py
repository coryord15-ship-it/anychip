#!/usr/bin/env python3
"""rocm_drift.py — read-only drift check against upstream.lock.json.

Compares a live fingerprint (JSON produced on the target box by
--capture, or any compatible file) against the lockfile and reports
UNCHANGED | DRIFTED with the exact changed fields. Never mutates anything.

Fingerprint fields compared: rocm_version, kernel, clang_version,
hipblaslt_tables_sha256 (optional), per-gfx CU counts.
"""
import argparse, json, sys, hashlib, os

def compare(lock, fp):
    diffs = []
    def chk(name, a, b):
        if a is not None and b is not None and a != b:
            diffs.append({"field": name, "locked": a, "live": b})
    chk("rocm_version", lock["rocm"]["version"], fp.get("rocm_version"))
    chk("kernel", lock["host"]["kernel"], fp.get("kernel"))
    chk("clang_version", lock["source_trees"]["staging-llvm"]["clang"], fp.get("staging_clang_major"))
    chk("hipblaslt_tables_sha256", lock.get("hipblaslt_tables_sha256"), fp.get("hipblaslt_tables_sha256"))
    live_devs = {d["gfx"]: d["cus"] for d in fp.get("devices", [])}
    for d in lock["devices"]:
        if d["gfx"] in live_devs:
            chk(f"cus[{d['gfx']}]", d["cus"], live_devs[d["gfx"]])
    return diffs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "upstream.lock.json"))
    ap.add_argument("--fingerprint", required=True)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    lock = json.load(open(a.lock))
    fp = json.load(open(a.fingerprint))
    diffs = compare(lock, fp)
    out = {"status": "DRIFTED" if diffs else "UNCHANGED", "diffs": diffs}
    if a.json:
        print(json.dumps(out, indent=1))
    else:
        print(out["status"])
        for d in diffs:
            print(f"  {d['field']}: locked={d['locked']} live={d['live']}")
    return 2 if diffs else 0

if __name__ == "__main__":
    sys.exit(main())
