"""Local, GPU-free tests for winner_registry.py (item 7).

Run: python3 tests/test_winner_registry.py   (exit 0 = all pass)
Covers: migration of the proven record cross-checked between
kernel_pick2.py and verify/expected.json (14 winners + 1 control --
the record itself, not the '16' shorthand in older notes), sha256
keying, exact lookup (control, winner, miss), integrity-hash tamper
detection (winner id and TF figure), key/identity mismatch detection,
save snapshot + rollback restoring bytes exactly, rollback with no
snapshot, and migrate refusing a corrupted expected.json.
"""
import hashlib, json, os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import winner_registry as wr

from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent
KP2 = os.environ.get("ANYCHIP_KERNEL_PICK2", str(_ROOT / "kernel_pick2.py"))
EXPECTED = os.environ.get("ANYCHIP_EXPECTED_JSON", str(_ROOT / "tests" / "fixtures" / "expected.json"))

fails = []
def expect(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


def test_winner_registry_end_to_end():
    reg, problems = wr.migrate(KP2, EXPECTED)
    expect(problems == [], f"migration cross-check clean (problems={problems})")
    expect(len(reg["entries"]) == 14, "14 winner entries migrated (the proven record)")
    expect(reg["control"]["shape"] == [2048, 4096, 4096], "control migrated: 2048,4096,4096")
    expect(reg["target"] == "gfx1201" and reg["dtype"] == "FP16", "target/dtype recorded")

    expect(wr.verify_registry(reg) == [], "fresh registry verifies")

    # keying
    k = wr.entry_key("gfx1201", "FP16", (1024, 2048, 2048))
    expect(len(k) == 64 and all(c in "0123456789abcdef" for c in k), "entry key is a sha256 hex digest")
    expect(wr.entry_key("gfx1201", "FP16", (1024, 2048, 2048)) == k, "key is deterministic")
    expect(wr.entry_key("gfx1201", "FP16", (1024, 2048, 4096)) != k, "different shape -> different key")
    expect(k in reg["entries"], "worst shape keyed in registry")

    # lookup
    hit = wr.lookup(reg, (1024, 2048, 2048))
    expect(hit and hit["winner_id"] == "a04f0100" and hit["winner_sol"] == 85920
           and hit["stock_tf"] == 45.6 and hit["best_tf"] == 159.2,
           "lookup worst shape -> verified winner a04f0100, sol 85920, 45.6 -> 159.2 TF")
    expect(wr.lookup(reg, (2048, 4096, 4096))["status"] == "CONTROL-HEALTHY", "lookup control shape -> control record")
    expect(wr.lookup(reg, (999, 999, 999)) is None, "unknown shape -> None (no fuzzy match, no claim)")
    expect(wr.lookup(reg, (1024, 2048, 4096)) is None, "near shape (K differs) -> None, never a silent match")

    # tamper detection
    import copy
    t = copy.deepcopy(reg)
    key128 = wr.entry_key("gfx1201", "FP16", (128, 2048, 2048))
    t["entries"][key128]["winner_id"] = "deadbeef"
    expect(any("integrity hash mismatch" in p for p in wr.verify_registry(t)),
           "hand-edited winner id -> integrity hash mismatch")
    t = copy.deepcopy(reg)
    t["entries"][key128]["best_tf"] = 999.9
    expect(any("integrity hash mismatch" in p for p in wr.verify_registry(t)),
           "hand-edited TF figure -> integrity hash mismatch")
    t = copy.deepcopy(reg)
    t["entries"]["0" * 64] = t["entries"].pop(key128)
    expect(any("key does not match" in p for p in wr.verify_registry(t)),
           "entry filed under a wrong key -> key/identity mismatch")

    # save / snapshot / rollback
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "winners.json")
        wr.save(reg, path)
        expect(not os.path.exists(path + ".prev"), "first save: no snapshot yet")
        before = open(path, "rb").read()
        mutated = copy.deepcopy(reg)
        del mutated["entries"][key128]
        # re-sign the control/entries container is not possible for a deleted
        # entry via verify (deletion changes count, not hashes) -- save accepts
        # it as a legitimate edit, snapshot must preserve the original bytes.
        wr.save(mutated, path)
        expect(open(path + ".prev", "rb").read() == before, "second save snapshots previous file byte-for-byte")
        expect(wr.rollback(path) is True, "rollback reports success with a snapshot present")
        expect(open(path, "rb").read() == before, "rollback restores the original bytes exactly")
        expect(wr.verify_registry(wr.load(path)) == [], "rolled-back registry verifies")
        expect(os.path.exists(path + ".rolled-away"), "displaced file kept at .rolled-away (rollback is reversible)")
        expect(wr.rollback(os.path.join(d, "nope.json")) is False, "rollback with no snapshot -> False, no crash")

    # migrate refuses corrupted cross-check source
    with tempfile.TemporaryDirectory() as d:
        bad = os.path.join(d, "expected.json")
        data = json.load(open(EXPECTED))
        data["shapes"][0]["winner_id_prefix"] = "ffffffff"
        json.dump(data, open(bad, "w"))
        _, probs = wr.migrate(KP2, bad)
        expect(probs != [], "corrupted expected.json -> migration reports cross-check problems")

    print("RESULT:", "ALL PASS" if not fails else f"{len(fails)} FAILURES")
    assert not fails, f"{len(fails)} check(s) failed: {fails}"


if __name__ == "__main__":
    try:
        test_winner_registry_end_to_end()
    except AssertionError as e:
        print(e)
        sys.exit(1)
    sys.exit(0)
