"""Phase 15 compare, best-known configs, A/B suggestions. CPU-only.

Fixture files under tests/fixtures/compare/ are labelled FIXTURE DATA.
They are not measurements and are never copied under chips/.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import report_card  # noqa: E402
from chip_layout.paths import iter_chip_dirs  # noqa: E402
from chip_layout.settings import render_template  # noqa: E402
from chip_layout.validate import validate_tree  # noqa: E402
from driver.handlers import call_tool  # noqa: E402
from unit_variation.ab_suggest import propose_experiments, write_suggestions  # noqa: E402
from unit_variation.compare import clock_normalize, compare_chip  # noqa: E402
from unit_variation.privacy import scan_public_blob  # noqa: E402
from unit_variation.stats import confidence_interval, summarize_values  # noqa: E402

FIX = ROOT / "tests" / "fixtures" / "compare"
MULTI = FIX / "multi-unit.json"
AB = FIX / "confirmed-ab.json"
FIXTURE_ADAPTERS = ROOT / "tests" / "fixtures" / "adapters" / "owner-roster.json"


def _load_validate_suggestions():
    import importlib.util
    script = ROOT / "scripts" / "validate_suggestions.py"
    spec = importlib.util.spec_from_file_location("validate_suggestions", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fixture_files_labelled():
    readme = (FIX / "README.md").read_text(encoding="utf-8")
    assert "FIXTURE DATA" in readme
    for path in (MULTI, AB):
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["fixture"] is True
        assert "FIXTURE DATA" in data["label"]
    chips = ROOT / "chips"
    blob = " ".join(p.name for p in chips.rglob("*") if p.is_file())
    assert "unit_aaaaaaaaaaaaaaaa" not in blob
    assert "fixture-gfx" not in blob


def test_clock_normalize_uses_stamped_clocks_only():
    assert clock_normalize(80.0, 2000, 2500) == 100.0
    assert clock_normalize(80.0, None, 2500) is None
    assert clock_normalize(None, 2000, 2500) is None


def test_phase9_stats_gain_ci_without_dropping_n():
    summary = summarize_values([100.0, 102.0, 90.0, 100.0, 50.0])
    assert summary["n"] == 5
    ci = confidence_interval(summary)
    assert ci["n"] == 5
    assert ci["low"] < summary["mean"] < ci["high"]
    one = confidence_interval(summarize_values([100.0]))
    assert one["low"] is None and one["high"] is None


def test_multi_unit_fixture_compare_keeps_every_unit():
    report = compare_chip("fixture-gfx", fixture=str(MULTI))
    assert report["fixture"] is True
    assert "FIXTURE DATA" in report["label"]
    assert report["n_units"] == 5
    assert report["units_kept"] is True
    assert report["averaged_away"] is False
    assert set(report["unit_ids"]) == {
        "unit_aaaaaaaaaaaaaaaa",
        "unit_bbbbbbbbbbbbbbbb",
        "unit_cccccccccccccccc",
        "unit_dddddddddddddddd",
        "unit_eeeeeeeeeeeeeeee",
    }
    groups = {(g["family"], g["unit"], g["kind"]): g for g in report["groups"]}
    assert len(report["groups"]) == 2
    kernel = groups[("iu4_wmma", "TOPS", "kernel")]
    workload = groups[("decode", "tok/s", "workload")]
    assert kernel["n_units"] == 5
    assert workload["n_units"] == 5
    assert kernel["unit"] != workload["unit"]
    # Unit D: 80 TOPS at 2000 MHz normalizes to 100 at the 2500 MHz median.
    by_unit = {row["unit_id"]: row for row in kernel["units"]}
    assert by_unit["unit_dddddddddddddddd"]["measured"] == 80.0
    assert abs(by_unit["unit_dddddddddddddddd"]["clock_normalized"] - 100.0) < 1e-9
    assert kernel["clock_normalized"] is True
    assert kernel["spread"]["n"] == 5
    assert kernel["confidence_interval"]["low"] is not None
    outlier_ids = {row["unit_id"] for row in kernel["outliers"]}
    assert "unit_eeeeeeeeeeeeeeee" in outlier_ids
    decomp = kernel["decomposition"]
    assert decomp["status"] == "correlation"
    leading = decomp["leading_explanations"]
    assert "driver_stack" in leading
    assert decomp["settings_explained"][0]["field"] == "driver_stack"
    assert decomp["settings_explained"][0]["explained_share"] > 0
    assert "cause" not in json.dumps(decomp).lower() or "not cause" in (
        decomp.get("note") or "").lower() or "not a cause" in json.dumps(decomp).lower()
    # tok/s group is separate and also sees the old-stack unit.
    assert workload["decomposition"]["leading_explanations"]


def test_best_known_correlation_label_on_fixture():
    report = compare_chip("fixture-gfx", fixture=str(MULTI))
    best = {row["family"]: row for row in report["best_known"]}
    iu4 = best["iu4_wmma"]
    assert iu4["measured"] == 102.0
    assert iu4["unit_id"] == "unit_bbbbbbbbbbbbbbbb"
    assert iu4["settings_id"] == "fix-stock"
    assert iu4["label"] == "correlation, n=5"
    assert iu4["confirmed"] is False
    assert "cause" not in iu4["label"]
    decode = best["decode"]
    assert decode["unit"] == "tok/s"
    assert decode["label"] == "correlation, n=5"


def test_controlled_ab_promotes_confirmed_label():
    report = compare_chip("fixture-ab", fixture=str(AB))
    assert report["n_units"] == 1
    assert report["controlled_ab"]
    pair = report["controlled_ab"][0]
    assert pair["setting"] == "power_limit"
    assert pair["label"] == "confirmed"
    best = report["best_known"][0]
    assert best["label"] == "confirmed"
    assert best["confirmed"] is True
    assert "power_limit" in best["confirmed_settings"]


def test_ab_generator_writes_valid_suggestions(tmp_path):
    report = compare_chip("fixture-gfx", fixture=str(MULTI))
    experiments = propose_experiments(report, date="2027-01-01")
    assert experiments
    assert any("A/B" in e["title"] for e in experiments)
    settings = tmp_path / "SETTINGS-AND-SUGGESTIONS.md"
    settings.write_text(render_template("fixture", "fixture-gfx"), encoding="utf-8")
    written = write_suggestions(settings, experiments)
    assert written["n_experiments"] == len(experiments)
    text = settings.read_text(encoding="utf-8")
    assert "## Make suggestions" in text
    assert "A/B" in text
    assert "Correlation is not cause" in text or "correlation" in text.lower()
    mod = _load_validate_suggestions()
    errors = mod.validate_settings_text(text, path=str(settings))
    assert errors == [], errors
    # Fixture suggestions must not be written under chips/.
    for _v, _c, folder in iter_chip_dirs(ROOT):
        body = (folder / "SETTINGS-AND-SUGGESTIONS.md").read_text(encoding="utf-8")
        assert "fixture-gfx" not in body
        assert "unit_aaaaaaaaaaaaaaaa" not in body


def _git_tracked_paths(prefix):
    """Return git-tracked paths under prefix, or None if git is unavailable."""
    try:
        proc = subprocess.run(
            ["git", "ls-files", "-z", "--", prefix],
            cwd=str(ROOT),
            capture_output=True,
            check=False,
        )
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    names = []
    for raw in proc.stdout.split(b"\0"):
        if raw:
            names.append(raw.decode("utf-8"))
    return names


def _copy_tracked_files(dest, prefix):
    tracked = _git_tracked_paths(prefix)
    if tracked is None:
        return False
    for rel in tracked:
        src = ROOT / rel
        if not src.is_file():
            continue
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
    return True


def _snapshot_unit_dirs():
    found = set()
    chips = ROOT / "chips"
    if not chips.is_dir():
        return found
    for records in chips.glob("*/*/records"):
        if not records.is_dir():
            continue
        for unit in records.iterdir():
            if unit.is_dir() and unit.name.startswith("unit_"):
                found.add(str(unit.relative_to(ROOT)))
    return found


# Used only when git is unavailable. A unit folder that appears after
# import is treated as untracked and left out of the hermetic copy.
_UNITS_AT_IMPORT = _snapshot_unit_dirs()


def _copy_chip_skipping_untracked_units(src, target):
    """Fallback when git is unavailable: skip unit folders not present at import."""
    def ignore(directory, names):
        skipped = []
        base = Path(directory)
        if base.name == "records":
            for name in names:
                unit = base / name
                if (name.startswith("unit_") and unit.is_dir()
                        and str(unit.relative_to(ROOT)) not in _UNITS_AT_IMPORT):
                    skipped.append(name)
        return skipped

    shutil.copytree(src, target, ignore=ignore)


def _committed_chip_root(tmp_path, chip_ids):
    """Copy git-tracked chip files into a temp root.

    Tests must not read the live chips/**/records tree, which a local
    chip init can extend with an untracked unit.
    """
    dest = tmp_path / "repo"
    (dest / "chips").mkdir(parents=True, exist_ok=True)
    for chip_id in chip_ids:
        vendor, cid, src = __import__(
            "chip_layout.paths", fromlist=["find_chip"]).find_chip(
                chip_id, root=ROOT)
        prefix = str(src.relative_to(ROOT))
        if not _copy_tracked_files(dest, prefix):
            target = dest / "chips" / vendor / cid
            _copy_chip_skipping_untracked_units(src, target)
    layout = ROOT / "chips" / "LAYOUT.json"
    shutil.copy2(layout, dest / "chips" / "LAYOUT.json")
    return dest


def test_real_chips_are_n1_honest(tmp_path):
    root = _committed_chip_root(
        tmp_path,
        ("gfx1201", "gfx1010", "gfx1036", "cpu-package-0", "cpu-igpu-9900"),
    )
    for chip_id in ("gfx1201", "gfx1010", "gfx1036", "cpu-package-0", "cpu-igpu-9900"):
        report = compare_chip(chip_id, root=root)
        assert report["n_units"] == 1, chip_id
        assert report["status"] == "n=1"
        assert report["fixture"] is False
        assert report["units_kept"] is True
        for group in report["groups"]:
            assert group["n_units"] == 1
            assert group["status"] == "n=1"
            assert group["decomposition"]["status"] == "UNVERIFIED"
            assert group["spread"]["n"] == 1
            assert group["outliers"] == []
        for row in report["best_known"]:
            assert row["label"] == "correlation, n=1"
            assert row["confirmed"] is False
        blob = json.dumps(report)
        assert "FIXTURE DATA" not in blob
        assert "unit_aaaaaaaaaaaaaaaa" not in blob


def test_real_gfx1201_keeps_committed_headline(tmp_path):
    root = _committed_chip_root(tmp_path, ("gfx1201",))
    report = compare_chip("gfx1201", root=root)
    measured = [
        row["measured"] for row in report["best_known"]
        if row["family"] == "iu4_wmma"
    ]
    assert 482.5 in measured or any(
        u.get("measured") == 482.5
        for g in report["groups"] if g["family"] == "iu4_wmma"
        for u in g["units"]
    )
    f16 = [
        g for g in report["groups"]
        if g["family"] == "f16_wmma" and g.get("spread", {}).get("n") == 1
        and g["units"][0]["measured"] in (108.5, 104.5)
    ]
    assert {g["units"][0]["measured"] for g in f16} >= {108.5, 104.5}


def test_report_card_across_units_n1(tmp_path):
    root = tmp_path / "repo"
    if not _copy_tracked_files(root, "."):
        shutil.copytree(
            ROOT, root,
            ignore=shutil.ignore_patterns(
                ".git", ".venv", "results", "__pycache__"),
        )
    report = report_card.build_report(
        "gfx1201", root=root, fixtures=str(FIXTURE_ADAPTERS))
    across = report["across_units"]
    assert across["title"] == "Across units"
    assert across["n_units"] == 1
    md = report_card.render_markdown(report)
    html = report_card.render_html(report)
    assert "## Across units" in md
    assert "n=1" in md
    assert "Across units" in html
    assert "correlation, n=1" in md
    assert across["fixture_copied"] is False
    blob = json.dumps(across)
    assert "FIXTURE DATA" not in blob


def test_privacy_scan_rejects_serial_hostname_username_email():
    problems = scan_public_blob({
        "unit_id": "unit_0123456789abcdef",
        "serial_number": "ABC123",
        "hostname": "lab-box",
        "username": "alice",
        "note": "mail me at person@example.com",
    })
    assert any("serial_number" in p for p in problems)
    assert any("hostname" in p for p in problems)
    assert any("username" in p for p in problems)
    assert any("email" in p for p in problems)


def test_data_validate_rejects_privacy_fields(tmp_path):
    # Copy is unnecessary: validate_tree on the real repo must pass, and a
    # synthetic record with a serial must fail scan via validate_record.
    from chip_layout.validate import validate_record
    problems, _w = validate_record(
        {
            "id": "bad",
            "sclk_stamp": 1,
            "attribution": {"pci": "0000:00:00.0", "source": "pci"},
            "config": "x",
            "measurement_class": "rig-measured",
            "counting_basis": "tops_v1",
            "source_commit": "fixture",
            "settings_id": "x",
            "serial_number": "NOPE",
            "email": "a@b.c",
        },
        path="fixture",
        chip_id="gfx1201",
        unit_folder="unit_x",
        folder_ids={"gfx1201"},
    )
    assert any("serial_number" in p for p in problems)
    tree = validate_tree(ROOT)
    assert tree["ok"], tree["problems"]


def test_cli_compare_json_real_and_fixture(tmp_path):
    root = _committed_chip_root(tmp_path, ("gfx1201",))
    proc = subprocess.run(
        [sys.executable, str(ROOT / "anychip_cli.py"), "compare", "gfx1201",
         "--root", str(root), "--json"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["n_units"] == 1
    assert payload["status"] == "n=1"
    proc2 = subprocess.run(
        [sys.executable, str(ROOT / "anychip_cli.py"), "compare",
         "--fixture", str(MULTI), "--json"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc2.returncode == 0, proc2.stderr
    fixture = json.loads(proc2.stdout)
    assert fixture["n_units"] == 5
    assert fixture["fixture"] is True


def test_mcp_compare_tool(tmp_path):
    root = _committed_chip_root(tmp_path, ("gfx1201",))
    payload = call_tool("compare", {
        "agent_name": "fixture-agent",
        "agent_version": "0.0-fixture",
        "chip_id": "gfx1201",
        "root": str(root),
    })
    assert payload["ok"] is True, payload
    assert payload["result"]["n_units"] == 1
    assert payload["result"]["status"] == "n=1"
    fixture = call_tool("compare", {
        "agent_name": "fixture-agent",
        "fixture": str(MULTI),
    })
    assert fixture["ok"] is True, fixture
    assert fixture["result"]["n_units"] == 5
    refused = call_tool("compare", {
        "fixture": str(MULTI),
        "write_suggestions": True,
    })
    assert refused["ok"] is False


def test_write_suggestions_on_temp_chip_copy(tmp_path):
    src = ROOT / "chips" / "amd" / "gfx1201"
    dest_root = _committed_chip_root(tmp_path, ("gfx1201",))
    dest = dest_root / "chips" / "amd" / "gfx1201"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "anychip_cli.py"), "compare", "gfx1201",
         "--root", str(dest_root), "--write-suggestions", "--json"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    text = (dest / "SETTINGS-AND-SUGGESTIONS.md").read_text(encoding="utf-8")
    assert "## Make suggestions" in text
    assert "second anonymized unit" in text
    mod = _load_validate_suggestions()
    errors = mod.validate_settings_text(text, path="copy")
    assert errors == [], errors
    # Real repo file stays unchanged by this test.
    real = (src / "SETTINGS-AND-SUGGESTIONS.md").read_text(encoding="utf-8")
    assert "second anonymized unit" not in real


def test_n1_honesty_ignores_an_extra_local_unit(tmp_path):
    extra = ROOT / "chips" / "amd" / "gfx1201" / "records" / "unit_extra_local_sim"
    try:
        extra.mkdir(exist_ok=True)
        (extra / "unit.json").write_text(
            json.dumps({
                "unit_id": "unit_extra_local_sim",
                "chip_id": "gfx1201",
                "note": "FIXTURE DATA extra local unit",
            }) + "\n",
            encoding="utf-8",
        )
        live = compare_chip("gfx1201", root=ROOT)
        assert live["n_units"] >= 2
        committed = _committed_chip_root(tmp_path, ("gfx1201",))
        honest = compare_chip("gfx1201", root=committed)
        assert honest["n_units"] == 1
        assert honest["status"] == "n=1"
        copied = committed / "chips" / "amd" / "gfx1201" / "records" / extra.name
        assert not copied.exists()
    finally:
        shutil.rmtree(extra, ignore_errors=True)
