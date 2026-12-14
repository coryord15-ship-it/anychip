#!/usr/bin/env python3
"""Tests for capability_table.py (capability table, component 1)."""
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import capability_table as ct
import dtype_registry

PASS = FAIL = 0


def check(label, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print(f"FAIL: {label}")


REG = dtype_registry.load_registry()
NTYPES = len(REG["types"])

GPU = {
    "device": "gfx-test", "kind": "gpu", "detail": "Test GPU",
    "source": "synthetic probe fixture",
    "cells": {
        "fp16": {"status": "native", "evidence": "probe measured", "measured": 5.4, "error": 0.0},
        "bf16": {"status": "shimmed", "evidence": "shim suite pass"},
        "fp64": {"status": "emulated", "evidence": "multi-word path, error stated", "error": 1e-12},
        "fp8_e4m3": {"status": "absent", "evidence": "probe: no such kernel"},
        # every other registry type omitted on purpose
    },
}
CPU = {
    "device": "cpu-test", "kind": "cpu", "detail": "Test CPU",
    "source": "synthetic cpuid fixture",
    "cells": {
        "fp32": {"status": "native", "evidence": "cpuid + measured GEMM"},
        "half": {"status": "native", "evidence": "alias for fp16 resolves"},
    },
}


def write(prof):
    fh = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump(prof, fh)
    fh.close()
    return fh.name


def load(prof):
    path = write(prof)
    try:
        return ct.load_profile(path, REG)
    finally:
        os.unlink(path)


def refuses(prof, label):
    try:
        load(prof)
        check(label, False)
    except ValueError:
        check(label, True)


def test_capability_table_end_to_end():
    # Loading + alias canonicalisation
    gpu = load(GPU)
    cpu = load(CPU)
    check("gpu profile loads", gpu["device"] == "gfx-test" and gpu["kind"] == "gpu")
    check("alias cell canonicalised to fp16", "fp16" in cpu["cells"] and "half" not in cpu["cells"])
    check("measured/error carried through", gpu["cells"]["fp16"]["measured"] == 5.4
          and gpu["cells"]["fp64"]["error"] == 1e-12)

    # Table build: full registry coverage, omitted = UNKNOWN never ABSENT
    table = ct.build_table([gpu, cpu], REG)
    check("one row per registry type", len(table["rows"]) == NTYPES
          and table["types"] == [e["name"] for e in REG["types"]])
    rows = {r["type"]: r for r in table["rows"]}
    check("supplied statuses preserved", rows["fp16"]["cells"]["gfx-test"]["status"] == "native"
          and rows["bf16"]["cells"]["gfx-test"]["status"] == "shimmed"
          and rows["fp64"]["cells"]["gfx-test"]["status"] == "emulated"
          and rows["fp8_e4m3"]["cells"]["gfx-test"]["status"] == "absent")
    check("omitted type is unknown, not absent",
          rows["int8"]["cells"]["gfx-test"]["status"] == "unknown"
          and rows["int8"]["cells"]["gfx-test"]["evidence"] == "not probed - no cell supplied")
    check("cpu row independent of gpu row", rows["fp32"]["cells"]["cpu-test"]["status"] == "native"
          and rows["fp32"]["cells"]["gfx-test"]["status"] == "unknown")

    # Summary counts + emulation floor reporting (reported, not applied)
    s = table["summary"]["gfx-test"]
    check("gpu counts sum to registry size", sum(s["counts"].values()) == NTYPES)
    check("gpu counts exact", s["counts"]["native"] == 1 and s["counts"]["shimmed"] == 1
          and s["counts"]["emulated"] == 1 and s["counts"]["absent"] == 1
          and s["counts"]["unknown"] == NTYPES - 4)
    check("emulation_pending lists absent+unknown, never native/shimmed/emulated",
          "fp8_e4m3" in s["emulation_pending"] and "int8" in s["emulation_pending"]
          and all(t not in s["emulation_pending"] for t in ("fp16", "bf16", "fp64"))
          and len(s["emulation_pending"]) == NTYPES - 3)
    check("floor does not upgrade cells", rows["fp8_e4m3"]["cells"]["gfx-test"]["status"] == "absent")

    # Deterministic
    check("deterministic", ct.build_table([load(GPU), load(CPU)], REG) == table)

    # Markdown rendering
    md = ct.render_markdown(table)
    check("markdown names both devices and kinds", "gfx-test (gpu" in md and "cpu-test (cpu" in md)
    check("markdown renders statuses upper-case", "| fp16 | NATIVE | NATIVE |" in md
          and "UNKNOWN" in md and "ABSENT" in md)
    check("markdown states the emulation floor", "emulatable in principle" in md
          and "emulation pending:" in md)

    # Refusals, never guesses
    bad = json.loads(json.dumps(GPU)); bad["cells"]["fp16"]["status"] = "sorta"
    refuses(bad, "bad status refuses")
    bad = json.loads(json.dumps(GPU)); bad["cells"]["nope"] = {"status": "native", "evidence": "x"}
    refuses(bad, "unknown registry type refuses")
    bad = json.loads(json.dumps(GPU)); bad["cells"]["fp16"]["evidence"] = ""
    refuses(bad, "empty evidence refuses")
    bad = json.loads(json.dumps(GPU)); del bad["cells"]["fp16"]["evidence"]
    refuses(bad, "missing evidence refuses")
    bad = json.loads(json.dumps(GPU)); bad["kind"] = "tpu"
    refuses(bad, "bad kind refuses")
    bad = json.loads(json.dumps(GPU)); bad["cells"]["fp16"]["measured"] = float("inf")
    refuses(bad, "non-finite measured refuses (json inf round-trip)")
    bad = json.loads(json.dumps(GPU)); bad["cells"]["fp16"]["measured"] = "fast"
    refuses(bad, "string measured refuses")
    bad = json.loads(json.dumps(CPU)); bad["cells"]["fp16"] = {"status": "native", "evidence": "dup"}
    refuses(bad, "alias + canonical duplicate refuses")
    bad = json.loads(json.dumps(GPU)); del bad["source"]
    refuses(bad, "missing source refuses")
    try:
        ct.build_table([gpu, gpu], REG)
        check("duplicate device refuses", False)
    except ValueError:
        check("duplicate device refuses", True)
    try:
        ct.build_table([], REG)
        check("no profiles refuses", False)
    except ValueError:
        check("no profiles refuses", True)
    try:
        ct.load_profile("/nonexistent/profile.json", REG)
        check("missing file refuses", False)
    except ValueError:
        check("missing file refuses", True)

    # CLI: markdown exit 0, JSON exit 0 and parseable, bad input exit 2
    here = os.path.dirname(os.path.abspath(__file__))
    tool = os.path.join(here, "..", "capability_table.py")
    p1, p2 = write(GPU), write(CPU)
    r = subprocess.run([sys.executable, tool, p1, p2], capture_output=True, text=True)
    check("CLI markdown exit 0", r.returncode == 0 and "Capability table" in r.stdout)
    r = subprocess.run([sys.executable, tool, p1, p2, "--json"], capture_output=True, text=True)
    ok = r.returncode == 0
    if ok:
        try:
            parsed = json.loads(r.stdout)
            ok = parsed["devices"] == ["gfx-test", "cpu-test"]
        except Exception:
            ok = False
    check("CLI --json exit 0 and parseable", ok)
    r = subprocess.run([sys.executable, tool, p1, p1], capture_output=True, text=True)
    check("CLI duplicate device exit 2", r.returncode == 2)
    os.unlink(p1); os.unlink(p2)

    print(f"capability_table: {PASS} passed, {FAIL} failed")
    assert FAIL == 0, f"{FAIL} check(s) failed"


if __name__ == "__main__":
    try:
        test_capability_table_end_to_end()
    except AssertionError:
        sys.exit(1)
    sys.exit(0)
