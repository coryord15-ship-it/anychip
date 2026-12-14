"""Local, GPU-free tests for the gotchas.yaml -> rocm_doctor wiring.

Run: python3 tests/test_doctor_gotchas.py   (exit 0 = all pass)
Covers: parsing the real gotchas.yaml, the gfx1010 override block, the
gfx1036 override warn/clear pair, the not-evaluable placement rule, the
hipBLASLt info rule by ROCm version, absent-target handling, and a
missing gotchas file degrading to UNKNOWN (never FAIL, never a crash).
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import rocm_doctor as doc

fails = []
def expect(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)

def by_id(sec):
    return {r["id"]: r for r in sec["rules"]}

CTX_1010_OVERRIDE = {"targets": {"gfx1010"}, "env": {"HSA_OVERRIDE_GFX_VERSION": "10.3.0"}, "rocm_version": "7.2.4"}
CTX_1010_CLEAR = {"targets": {"gfx1010"}, "env": {}, "rocm_version": "7.2.4"}
CTX_1036_NO_OVERRIDE = {"targets": {"gfx1036"}, "env": {}, "rocm_version": "7.2.4"}
CTX_1036_OVERRIDE = {"targets": {"gfx1036"}, "env": {"HSA_OVERRIDE_GFX_VERSION": "10.3.0"}, "rocm_version": "7.2.4"}


def test_doctor_gotchas_end_to_end():
    # 1. parsing the real file
    rules = doc.load_gotchas()
    expect(rules is not None and len(rules) == 5, "load_gotchas parses the real gotchas.yaml (5 rules)")
    ids = [r["id"] for r in rules]
    expect(ids == ["gfx1010-hsa-override-aperture", "gfx1036-hsa-override-unlock",
                   "igpu-big-model-freeze", "hipblaslt-api-7.2-heuristic",
                   "rocsparse-spmv-null-temp-buffer"],
           "rule ids parsed in file order")
    expect(all(r.get("predicate") for r in rules), "every rule carries a parsed predicate")
    expect(rules[0]["predicate"].get("env_set") == "HSA_OVERRIDE_GFX_VERSION",
           "flow-style predicate parsed (env_set)")

    # 2. gfx1010 block rule
    r = by_id(doc.section_gotchas(CTX_1010_OVERRIDE))["gfx1010-hsa-override-aperture"]
    expect(r["triggered"] and r["status"] == doc.FAIL, "gfx1010 + override set -> block rule triggered, FAIL")
    expect(doc.section_gotchas(CTX_1010_OVERRIDE)["status"] == doc.FAIL, "section FAILs when a block rule triggers")
    r = by_id(doc.section_gotchas(CTX_1010_CLEAR))["gfx1010-hsa-override-aperture"]
    expect(r["triggered"] is False and r["status"] == doc.PASS, "gfx1010 + no override -> block rule clear, PASS")

    # 3. gfx1036 warn rule
    r = by_id(doc.section_gotchas(CTX_1036_NO_OVERRIDE))["gfx1036-hsa-override-unlock"]
    expect(r["triggered"] and r["status"] == doc.UNKNOWN, "gfx1036 + override missing -> warn triggered, UNKNOWN not FAIL")
    r = by_id(doc.section_gotchas(CTX_1036_OVERRIDE))["gfx1036-hsa-override-unlock"]
    expect(r["triggered"] is False and r["status"] == doc.PASS, "gfx1036 + override set -> warn rule clear, PASS")

    # 4. placement/model rule is never guessed
    r = by_id(doc.section_gotchas(CTX_1036_NO_OVERRIDE))["igpu-big-model-freeze"]
    expect(r["triggered"] is None and r["status"] == doc.UNKNOWN, "placement/model rule -> not evaluable, UNKNOWN")

    # 5. hipBLASLt info rule by version
    r = by_id(doc.section_gotchas({**CTX_1010_CLEAR, "rocm_version": "7.2.4"}))["hipblaslt-api-7.2-heuristic"]
    expect(r["triggered"] and r["status"] == doc.PASS, "ROCm 7.2.4 -> info rule noted, PASS (not a failure)")
    r = by_id(doc.section_gotchas({**CTX_1010_CLEAR, "rocm_version": "6.4.0"}))["hipblaslt-api-7.2-heuristic"]
    expect(r["triggered"] is False, "ROCm 6.4.0 -> info rule clear")
    r = by_id(doc.section_gotchas({**CTX_1010_CLEAR, "rocm_version": None}))["hipblaslt-api-7.2-heuristic"]
    expect(r["triggered"] is None and r["status"] == doc.UNKNOWN, "unknown ROCm version -> info rule UNKNOWN, not guessed")

    # 6. absent target + missing file
    r = by_id(doc.section_gotchas(CTX_1010_CLEAR))["gfx1036-hsa-override-unlock"]
    expect(r["triggered"] is None and r["status"] == doc.UNKNOWN, "gfx1036 absent -> its rule UNKNOWN, not clear")
    sec = doc.section_gotchas(CTX_1010_CLEAR, path="/nonexistent/gotchas.yaml")
    expect(sec["status"] == doc.UNKNOWN and sec["rules"] == [], "missing gotchas.yaml -> section UNKNOWN, no crash")

    print("RESULT:", "ALL PASS" if not fails else f"{len(fails)} FAILURES")
    assert not fails, f"{len(fails)} check(s) failed: {fails}"


if __name__ == "__main__":
    try:
        test_doctor_gotchas_end_to_end()
    except AssertionError:
        sys.exit(1)
    sys.exit(0)
