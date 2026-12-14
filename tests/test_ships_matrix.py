import json, os, subprocess, sys, tempfile
from pathlib import Path
HERE = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, HERE)
import ships_matrix as sm
import gen_ships_matrix as gen

fails = []
def expect(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond: fails.append(msg)

def report(target, statuses, rocm="7.2.4-fixture"):
    names = ["compiler", "devlibs", "installed-rocblas"]
    layers = [{"name": n, "group": "build", "status": s, "evidence": "x"}
              for n, s in zip(names, statuses)]
    bf = any(s == "fail" for s in statuses)
    return {"target": target, "isa": "0.0.0", "rocm_version": rocm, "mode": "full",
            "tree_commit": None, "layers": layers,
            "build_ship": "not-ready" if bf else "build/ship ready",
            "runtime": "not-run"}


def test_ships_matrix_end_to_end():
    # --- unit: rendering + verdicts ---
    m = sm.build_matrix([report("gfx1201", ["pass", "pass", "pass"]),
                         report("gfx1010", ["pass", "pass", "fail"]),
                         report("gfx1036", ["pass", "unknown", "fail"])])
    expect(m["targets"] == ["gfx1201", "gfx1010", "gfx1036"], "target order preserved")
    expect(m["failing_layers"]["gfx1010"] == ["installed-rocblas"], "failing layers listed per target")
    md = sm.render_markdown(m)
    expect("| compiler | build | PASS | PASS | PASS |" in md, "matrix row renders statuses")
    expect("UNKNOWN" in md and "| devlibs | build | PASS | PASS | UNKNOWN |" in md,
           "UNKNOWN preserved, never folded into PASS/FAIL")
    expect("build/ship ready" in md and "not-ready" in md, "verdict row renders both states")

    # --- unit: refusals ---
    try:
        sm.build_matrix([report("gfx1201", ["pass"] * 3), report("gfx1201", ["pass"] * 3)])
        expect(False, "duplicate target refused")
    except ValueError as e:
        expect("duplicate" in str(e), "duplicate target refused")
    bad = report("gfx1201", ["pass"] * 3); bad["layers"][0]["status"] = "green"
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(bad, f); path = f.name
        sm.load_report(path); expect(False, "bad status refused")
    except ValueError as e:
        expect("bad status" in str(e), "bad status refused")
    skew = report("gfx1036", ["pass"] * 3); skew["layers"] = skew["layers"][:2]
    try:
        sm.build_matrix([report("gfx1201", ["pass"] * 3), skew]); expect(False, "layer skew refused")
    except ValueError as e:
        expect("mismatch" in str(e), "layer skew refused")
    try:
        sm.load_report("/nonexistent/report.json"); expect(False, "missing file refused")
    except ValueError as e:
        expect("no such report" in str(e), "missing file refused")

    # --- CLI exit codes ---
    with tempfile.TemporaryDirectory() as td:
        p1 = os.path.join(td, "a.json"); json.dump(report("gfx1201", ["pass"] * 3), open(p1, "w"))
        p2 = os.path.join(td, "b.json"); json.dump(report("gfx1201", ["pass"] * 3), open(p2, "w"))
        r = subprocess.run([sys.executable, f"{HERE}/ships_matrix.py", p1, p2],
                           capture_output=True, text=True)
        expect(r.returncode == 2 and "duplicate" in r.stderr, "CLI duplicate -> exit 2")
        r = subprocess.run([sys.executable, f"{HERE}/ships_matrix.py", p1],
                           capture_output=True, text=True)
        expect(r.returncode == 0 and "gfx1201" in r.stdout, "CLI single report -> exit 0 + matrix")

    # --- integration: fixtures -> real checker2 runs -> matrix matches ground truth ---
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "ships-matrix.md")
        matrix = gen.generate(out)
        core = {r["layer"]: r["cells"] for r in matrix["rows"]}
        for target, passing in gen.GROUND_TRUTH.items():
            for layer in ("compiler", "devlibs", "rocblas-gate", "tensile-gates", "installed-rocblas"):
                want = "pass" if layer in passing else "fail"
                expect(core[layer][target] == want, f"fixture matrix {target}/{layer} == {want}")
        expect(matrix["build_ship"]["gfx1201"] == "build/ship ready", "gfx1201 fixture verdict ready")
        expect(all(matrix["build_ship"][t] == "not-ready" for t in ("gfx1010", "gfx1036", "gfx1310")),
               "gfx1010/1036/1310 fixture verdicts not-ready")
        text = open(out).read()
        expect("fixture" in text.lower() and "NOT a fresh box run" in text,
               "generated document labels itself fixture-based, not a box run")

    print("RESULT:", "ALL PASS" if not fails else f"{len(fails)} FAILURES")
    assert not fails, f"{len(fails)} check(s) failed: {fails}"


if __name__ == "__main__":
    try:
        test_ships_matrix_end_to_end()
    except AssertionError as e:
        print(e)
        sys.exit(1)
    sys.exit(0)
