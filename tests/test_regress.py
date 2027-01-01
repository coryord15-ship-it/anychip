"""Phase 5 regression-diff and verdict-expiry tests. CPU-only.

Fixture runs under tests/fixtures/regress/ are labelled fixture data.
They are not measurements.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import battery_scheduler as bs  # noqa: E402
import regress  # noqa: E402
import report_card  # noqa: E402

FIX_A = ROOT / "tests" / "fixtures" / "regress" / "stack-a.json"
FIX_B = ROOT / "tests" / "fixtures" / "regress" / "stack-b.json"
FIXTURE_ADAPTERS = ROOT / "tests" / "fixtures" / "adapters" / "owner-roster.json"


def test_sentinel_set_has_nine_items():
    data = regress.load_sentinel_set(ROOT)
    ids = [item["id"] for item in data["sentinels"]]
    assert ids == [f"S{i}" for i in range(1, 10)]
    md = (ROOT / "campaigns" / "SENTINEL-SET.md").read_text(encoding="utf-8")
    for sid in ids:
        assert f"| {sid} |" in md
    ledger = json.loads((ROOT / "findings-ledger.json").read_text(encoding="utf-8"))
    assert ledger.get("stack", {}).get("rocm") == "7.2.4"
    assert all(e.get("measured_on", {}).get("lock") == "upstream.lock.json"
               for e in ledger["entries"])


def test_fixture_runs_are_labelled_not_measurements():
    for path in (FIX_A, FIX_B):
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["fixture"] is True
        assert "FIXTURE DATA" in data["label"]
        assert "not a real measurement" in data["label"]
        for cell in data["cells"]:
            assert "fixture" in str(cell.get("unit") or "fixture")
    readme = (ROOT / "tests" / "fixtures" / "regress" / "README.md").read_text(
        encoding="utf-8")
    assert "not measurements" in readme.lower() or "not a measurement" in readme.lower() or "not measurements from any" in readme


def test_fixture_diff_counts_and_boundary_fields():
    run_a = regress.load_run(FIX_A, root=ROOT)
    run_b = regress.load_run(FIX_B, root=ROOT)
    diff = regress.diff_runs(run_a, run_b, noise=0.05, sentinel_only=True, root=ROOT)
    assert diff["fixture"] is True
    assert diff["summary"]["slower"] == 1
    assert diff["summary"]["faster_or_fixed"] == 2
    assert diff["summary"]["changed_verdict"] == 2
    assert diff["summary"]["text"] == (
        "1 cells slower, 2 faster/fixed, 2 changed verdict")
    by_id = {row["id"]: row for row in diff["cells"]}
    assert by_id["S1"]["flags"]["slower"] is True
    assert by_id["S2"]["flags"]["faster_or_fixed"] is True
    assert by_id["S3"]["flags"]["changed_verdict"] is True
    assert by_id["S4"]["flags"]["within_noise"] is True
    assert by_id["S5"]["flags"]["faster_or_fixed"] is True
    assert by_id["S5"]["flags"]["changed_verdict"] is True
    assert "full/fixture-extra" not in by_id
    for row in diff["cells"]:
        for side in ("boundary_a", "boundary_b"):
            boundary = row[side]
            for key in ("device", "driver", "rocm", "clang", "shape", "date"):
                assert key in boundary
    for row in diff["cells"]:
        for side in ("a", "b"):
            assert (row.get(side) or {}).get("verdict") != "BLOCKED"
    md = regress.render_markdown(diff)
    assert "FIXTURE DATA" in md
    assert "1 cells slower, 2 faster/fixed, 2 changed verdict" in md
    assert "device=" in md and "rocm=" in md


def test_noise_threshold_and_full_scope():
    run_a = regress.load_run(FIX_A, root=ROOT)
    run_b = regress.load_run(FIX_B, root=ROOT)
    loose = regress.diff_runs(run_a, run_b, noise=0.25, sentinel_only=True, root=ROOT)
    # 20% moves on S1/S2 fall inside a 0.25 noise band.
    assert loose["summary"]["slower"] == 0
    assert loose["summary"]["faster_or_fixed"] == 1  # S5 verdict fix
    assert loose["summary"]["changed_verdict"] == 2
    full = regress.diff_runs(run_a, run_b, noise=0.05, sentinel_only=False, root=ROOT)
    ids = {row["id"] for row in full["cells"]}
    assert "full/fixture-extra" in ids
    extra = next(r for r in full["cells"] if r["id"] == "full/fixture-extra")
    assert extra["flags"]["slower"] is True
    assert full["summary"]["slower"] == 2


def test_cli_writes_markdown_and_json(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(ROOT / "anychip_cli.py"), "regress",
         "--a", str(FIX_A), "--b", str(FIX_B),
         "--out", str(tmp_path)],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    assert "1 cells slower, 2 faster/fixed, 2 changed verdict" in proc.stdout
    assert "FIXTURE DATA" in proc.stdout
    md = (tmp_path / "regress-diff.md").read_text(encoding="utf-8")
    payload = json.loads((tmp_path / "regress-diff.json").read_text(encoding="utf-8"))
    assert "S1" in md
    assert payload["summary"]["changed_verdict"] == 2
    proc_json = subprocess.run(
        [sys.executable, str(ROOT / "anychip_cli.py"), "regress",
         "--a", str(FIX_A), "--b", str(FIX_B), "--json"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc_json.returncode == 0, proc_json.stderr
    parsed = json.loads(proc_json.stdout)
    assert parsed["summary"]["slower"] == 1


def test_stale_when_lock_differs_from_measured_stack():
    lock = regress.load_lock(ROOT)
    current = regress.stack_from_lock(lock)
    measured = {
        "rocm": "7.2.4",
        "driver": "in-tree amdgpu",
        "clang": "24",
    }
    same = regress.judge_stale(measured, current)
    assert same["stale"] is False
    bumped = dict(current)
    bumped["rocm"] = "7.3.0-fixture"
    stale = regress.judge_stale(measured, bumped)
    assert stale["stale"] is True
    assert stale["expiry"] == "STALE"
    assert any(d["field"] == "rocm" for d in stale["diffs"])
    untied = regress.judge_stale({}, current)
    assert untied["stale"] is True


def test_report_card_flags_stale_verdicts_when_lock_moves(tmp_path):
    report = report_card.build_report(
        "gfx1201", root=ROOT, fixtures=str(FIXTURE_ADAPTERS))
    md = report_card.render_markdown(report)
    html = report_card.render_html(report)
    assert "Expiry" in md and "Expiry" in html
    assert "STALE" in md or "Stale verdicts:" in md
    # Current lock matches ROCm 7.2.4 evidence; a moved lock must flag STALE.
    lock = json.loads((ROOT / "upstream.lock.json").read_text(encoding="utf-8"))
    lock["rocm"]["version"] = "7.3.0-fixture"
    fake_root = tmp_path / "root"
    # Reuse the real tree via ANYCHIP is hard; judge rows directly.
    current = regress.stack_from_lock(lock)
    stale_rows = []
    for row in report["rows"]:
        if row.get("measured") is None:
            continue
        judged = regress.judge_stale(row.get("stack") or {}, current)
        if judged["stale"]:
            stale_rows.append(row["id"])
    assert stale_rows
    # Committed sample cards carry the expiry column after regeneration.
    committed = (ROOT / "reports" / "rx-9070-xt.md").read_text(encoding="utf-8")
    assert "Expiry" in committed
    assert "Stale verdicts:" in committed


def test_findings_expire_against_moved_lock():
    ledger = regress.load_findings(ROOT)
    lock = regress.load_lock(ROOT)
    current = regress.expire_findings(ledger, lock)
    assert current["stale"] == 0
    moved = json.loads(json.dumps(lock))
    moved["rocm"]["version"] = "7.3.0-fixture"
    expired = regress.expire_findings(ledger, moved)
    assert expired["stale"] == len(ledger["entries"])
    assert all(e["expiry"] == "STALE" for e in expired["entries"])
    # Ledger edits post nothing.
    assert all("NOT POSTED" in (e.get("status") or "NOT POSTED")
               or e.get("post_url") for e in ledger["entries"])


def test_scheduler_runs_sentinel_set_first(tmp_path):
    out = tmp_path / "sentinel-set-run"
    bs.run_battery(
        out_dir=str(out), dry_run=True, catalog="fake", seed=1,
        sentinel_every=100, sentinel_set=True, job_id="sentinel-set-job")
    rows = [json.loads(line) for line in
            (out / "results.jsonl").read_text().splitlines() if line]
    set_rows = [r for r in rows if r.get("kind") == "sentinel_set"]
    assert len(set_rows) == 9
    assert [r["cell_id"] for r in set_rows] == [
        f"sentinel-set/S{i}" for i in range(1, 10)]
    # Sentinel-set rows appear before the first battery cell.
    first_cell = next(i for i, r in enumerate(rows) if r.get("kind") == "cell")
    last_set = max(i for i, r in enumerate(rows) if r.get("kind") == "sentinel_set")
    assert last_set < first_cell
    for row in set_rows:
        assert row["status"] != "BLOCKED"
        assert row["status"] in bs.RESULT_STATUSES
        for key in ("device", "driver", "rocm", "clang", "shape", "date"):
            assert key in row["boundary"]
    plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    assert plan["sentinel_set"] is True
    assert len(plan["sentinel_set_ids"]) == 9
