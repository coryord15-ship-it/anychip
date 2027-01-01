"""Per-chip layout, coverage, init, validate, and pre-move card values."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from chip_layout.coverage import coverage_for_chip  # noqa: E402
from chip_layout.paths import resolve_profile, LegacyPathError  # noqa: E402
from chip_layout.scaffold import init_chip  # noqa: E402
from chip_layout.validate import validate_tree  # noqa: E402

INV = ROOT / "tests" / "fixtures" / "inventory" / "owner-rig.json"
PRE = ROOT / "tests" / "fixtures" / "pre-move-cards"
HEADLINES = (
    "482.5",
    "240.3",
    "108.5",
    "104.5",
    "905.4",
    "462.6",
    "213.7",
    "380.6",
    "382.6",
)


def _measured_tokens(text):
    return re.findall(r"\b\d+\.\d+\b", text)


def test_legacy_profile_shim_and_error():
    path = resolve_profile("profiles/gfx1201.json", root=ROOT)
    assert path == ROOT / "chips" / "amd" / "gfx1201" / "profile.json"
    try:
        resolve_profile("profiles/does-not-exist.json", root=ROOT)
        assert False, "expected error"
    except (FileNotFoundError, LegacyPathError):
        pass


def test_profile_values_unchanged_after_move():
    profile = json.loads(
        (ROOT / "chips/amd/gfx1201/profile.json").read_text(encoding="utf-8"))
    iu4 = profile["substrate"]["iu4_wmma"]["settlement"]["feedback_matched_fb1"]
    iu8 = profile["substrate"]["iu8_wmma"]["settlement"]["feedback_matched_fb1"]
    f16 = profile["substrate"]["f16_wmma"]["settlement"]["best_config"]
    sw = profile["substrate"]["swmmac_2_4_sparse"]["measured_eff_tops"]
    assert iu4["best_config_tops"] == 482.5
    assert iu8["best_config_tops"] == 240.3
    assert f16["f32_acc_tf"] == 108.5
    assert f16["f16_acc_tf"] == 104.5
    assert sw["iu4_16x16x64"]["settlement_best"]["eff_tops"] == 905.4
    assert sw["iu8_16x16x32"]["settlement_best"]["eff_tops"] == 462.6
    assert sw["f16_16x16x32"]["settlement_best"]["eff_tops"] == 213.7
    assert sw["fp8_fp8_16x16x32"]["settlement_ilp4"]["eff_tops"] == 382.6
    assert sw["fp8_bf8_16x16x32"]["settlement_ilp4"]["eff_tops"] == 380.6
    assert sw["iu4_16x16x64"]["settlement_960w_1chain"] == 759.9


def test_regenerated_cards_match_pre_move_values(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(ROOT / "report_card.py"), "gfx1201",
         "--format", "md", "--out", str(tmp_path),
         "--fixtures", str(ROOT / "tests/fixtures/adapters/owner-roster.json")],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    new = (tmp_path / "rx-9070-xt.md").read_text(encoding="utf-8")
    old = (PRE / "rx-9070-xt.md").read_text(encoding="utf-8")
    for token in HEADLINES:
        assert token in old, token
        assert token in new, token
    # Path strings may change; measured tokens must not.
    old_vals = [t for t in _measured_tokens(old) if t in HEADLINES or t.startswith("38")]
    new_vals = [t for t in _measured_tokens(new) if t in HEADLINES or t.startswith("38")]
    assert old_vals == new_vals
    for token in HEADLINES:
        assert old.count(token) == new.count(token), token


def test_validate_tree_passes():
    report = validate_tree(ROOT)
    assert report["ok"], report["problems"]


def test_chip_init_existing_adds_unit_only():
    result = init_chip(
        device="gpu0", fixtures=str(INV), root=ROOT, dry_run=True)
    assert result["existed"] is True
    assert result["chip_id"] == "gfx1201"
    assert result["coverage"]
    assert result["coverage"]["recommended_plan"]["confirm_subset"]


def test_coverage_gfx1201():
    cov = coverage_for_chip("gfx1201", root=ROOT)
    assert cov["n_units"] >= 1
    assert cov["done"]
    assert cov["recommended_plan"]["rerun_everything"]["available"] is True
    families = {row["family"] for row in cov["done"]}
    assert "iu4_wmma" in families


def test_settings_files_validate():
    import importlib.util
    script = ROOT / "scripts" / "validate_suggestions.py"
    spec = importlib.util.spec_from_file_location("validate_suggestions", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    errors = mod.validate_all_settings(ROOT)
    assert errors == [], errors


def test_cli_coverage_and_validate():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "anychip_cli.py"), "coverage", "gfx1201"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    assert "482.5" not in proc.stdout or "Coverage" in proc.stdout
    proc2 = subprocess.run(
        [sys.executable, str(ROOT / "anychip_cli.py"), "validate",
         "chips/amd/gfx1201"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc2.returncode == 0, proc2.stdout + proc2.stderr


def test_scheduler_gaps_and_confirm(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(ROOT / "battery_scheduler.py"),
         "--dry-run", "--gaps-only", "--confirm-subset",
         "--chip", "gfx1201", "--out", str(tmp_path), "--json"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    plan = json.loads((tmp_path / "plan.json").read_text(encoding="utf-8"))
    assert plan["mode"] == "gaps-plus-confirm-subset"
    kinds = {c["kind"] for c in plan["cells"]}
    assert "confirm" in kinds
