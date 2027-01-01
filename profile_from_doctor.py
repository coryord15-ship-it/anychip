#!/usr/bin/env python3
"""profile_from_doctor.py — promote a rocm-doctor JSON report into a
versioned HardwareProfile (schema_version 1)."""
import json, sys

def convert(doc, lock):
    prof = {
        "schema_version": 1,
        "os_runtime": "linux-kfd",
        "vendor": "amd",
        "adapter": "rocm",
        "rocm_version": lock["rocm"]["version"],
        "kernel": lock["host"]["kernel"],
        "devices": [],
        "sections": {k: doc.get(k, {}).get("status", "unknown")
                     for k in ("devices", "permissions", "targets", "smokes", "clocks")},
        "verdict": doc.get("verdict", "unknown"),
    }
    lock_devs = {d["gfx"]: d for d in lock["devices"]}
    for a in doc.get("devices", {}).get("agents", []):
        gfx = a["target"]; ld = lock_devs.get(gfx, {})
        prof["devices"].append({
            "gfx": gfx, "cus": a["cus"],
            "node_id": ld.get("node_id"), "link_type": ld.get("link_type"),
            "name": ld.get("name"), "vram_gb": ld.get("vram_gb"),
            "vendor": "amd", "adapter": "rocm",
        })
    return prof

def validate(p):
    errs = []
    if p.get("schema_version") != 1: errs.append("schema_version")
    if p.get("os_runtime") != "linux-kfd": errs.append("os_runtime")
    for d in p.get("devices", []):
        for k in ("gfx", "cus", "node_id", "link_type"):
            if k not in d: errs.append(f"device missing {k}")
    return errs

if __name__ == "__main__":
    doc = json.load(open(sys.argv[1]))
    lock = json.load(open(sys.argv[2]))
    p = convert(doc, lock)
    errs = validate(p)
    print(json.dumps(p, indent=1))
    print("VALIDATION:", "PASS" if not errs else f"FAIL {errs}", file=sys.stderr)
    sys.exit(1 if errs else 0)
