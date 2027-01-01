"""Phase 12 ideas.json loader. Fixture files are labelled FIXTURE DATA."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from questions.catalog import load_catalog, parse_ideas, parse_ideas_json
from questions.cli import main as questions_main

ROOT = Path(__file__).resolve().parent.parent
IDEAS = ROOT / "tests" / "fixtures" / "questions" / "ideas.json"


def _tree(tmp_path, *, ideas_json=False, ideas_md=False, tags=0):
    root = tmp_path / "repo"
    (root / "campaigns" / "fp8-2000").mkdir(parents=True)
    shutil.copy(ROOT / "dtype_registry.json", root / "dtype_registry.json")
    shutil.copy(
        ROOT / "campaigns" / "fp8-2000" / "LEDGER.md",
        root / "campaigns" / "fp8-2000" / "LEDGER.md",
    )
    if ideas_json:
        shutil.copy(IDEAS, root / "campaigns" / "fp8-2000" / "ideas.json")
    if ideas_md:
        (root / "campaigns" / "fp8-2000" / "fp8-2000-ideas.md").write_text(
            "0001 | FIXTURE DATA: markdown idea\n", encoding="utf-8")
    if tags:
        lines = [f"{i:04d} | CORE" for i in range(1, tags + 1)]
        (root / "campaigns" / "fp8-2000" / "GRID-RULES.md").write_text(
            "\n".join(lines) + "\n", encoding="utf-8")
    return root


def test_ideas_json_fixture_labelled():
    data = json.loads(IDEAS.read_text(encoding="utf-8"))
    assert "FIXTURE DATA" in data["label"]
    parsed = parse_ideas_json(IDEAS)
    assert parsed["0001"] == "FIXTURE DATA: idea one"


def test_ideas_json_is_canonical_and_stats_stay_fixture(tmp_path):
    root = _tree(tmp_path, ideas_json=True, tags=0)
    catalog = load_catalog(root=root)
    assert catalog["fixture"] is True
    assert catalog["label"] == "FIXTURE DATA"
    assert catalog["questions"][0]["text"] == "FIXTURE DATA: idea one"
    assert catalog["questions"][0]["text_source"] == "ideas.json"
    assert catalog["n_per_id_tags"] == 0
    assert "per-id tags: 0/2000" in catalog["missing"]
    assert catalog["questions"][0]["tag"]  # fixture tag, not invented from ideas


def test_markdown_ideas_still_load(tmp_path):
    root = _tree(tmp_path, ideas_md=True)
    catalog = load_catalog(root=root)
    assert catalog["questions"][0]["text_source"] == "fp8-2000-ideas.md"
    assert "markdown idea" in catalog["questions"][0]["text"]
    assert catalog["fixture"] is True


def test_stats_names_missing_per_id_tags(tmp_path, capsys, monkeypatch):
    root = _tree(tmp_path, ideas_json=True)
    monkeypatch.setenv("ANYCHIP_ROOT", str(root))
    rc = questions_main(["stats"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "FIXTURE DATA" in out
    assert "missing: per-id tags: 0/2000" in out


def test_parse_ideas_json_accepts_id_keyed_object(tmp_path):
    path = tmp_path / "ideas.json"
    path.write_text(json.dumps({
        "1": {"n": 1, "family": "FMT", "text": "FIXTURE DATA: keyed idea"},
    }), encoding="utf-8")
    assert parse_ideas_json(path)["0001"] == "FIXTURE DATA: keyed idea"


def test_derived_tags_when_ideas_and_grid_rules_exist(tmp_path):
    root = _tree(tmp_path, ideas_json=True)
    grid = root / "campaigns" / "fp8-2000" / "GRID-RULES.md"
    grid.write_text(
        "ROLE = all of SERVE 90 + TRAIN 110 + MODEL 50 = 250\n"
        "SCALEQ = SCALE family core\n",
        encoding="utf-8",
    )
    catalog = load_catalog(root=root)
    assert catalog["source"] == "derived"
    assert catalog["label"] == "DERIVED"
    assert catalog["fixture"] is False
    assert catalog["questions"][0]["tag_label"] == "DERIVED"
    prov = catalog["tag_provenance"]
    assert prov["tagger_version"]
    assert prov["grid_rules_sha256"]
    assert "derived_counts" in prov and "designed_counts" in prov


def test_role_family_rule_is_exact():
    from questions.tagger import classify_one
    assert classify_one("SERVE", "anything")[0] == "ROLE"
    assert classify_one("TRAIN", "anything")[0] == "ROLE"
    assert classify_one("MODEL", "anything")[0] == "ROLE"
    assert classify_one("SCALE", "per-row scale error")[0] == "SCALEQ"


def test_committed_only_when_ideas_and_2000_tags(tmp_path):
    root = _tree(tmp_path, ideas_json=True, tags=2000)
    catalog = load_catalog(root=root)
    assert catalog["source"] == "committed"
    assert catalog["fixture"] is False
    assert catalog["missing"] == []
    assert catalog["questions"][0]["tag"] == "CORE"


def test_type_specific_idea_is_flagged_not_expanded(tmp_path):
    root = _tree(tmp_path, ideas_json=True)
    ideas = root / "campaigns" / "fp8-2000" / "ideas.json"
    ideas.write_text(json.dumps({
        "label": "FIXTURE DATA - not a real measurement",
        "ideas": [
            {"n": 1, "family": "NUM", "text": "FIXTURE DATA: ask every dtype"},
            {"n": 2, "family": "NUM", "text": "FIXTURE DATA: fp8 E4M3 only"},
        ],
    }), encoding="utf-8")
    catalog = load_catalog(root=root)
    assert catalog["questions"][0]["applies_to"] == "all"
    assert catalog["questions"][1]["applies_to"] == "review"
    assert catalog["questions"][1]["text"] == "FIXTURE DATA: fp8 E4M3 only"
    assert "0002" in catalog["review_ids"]
    from questions.expand import expand_format
    expanded = expand_format("fp16", catalog=catalog)
    ids = {row["id"] for row in expanded["questions"]}
    assert "0001" in ids
    assert "0002" not in ids


def test_ideas_catalog_home_and_old_path_shim(tmp_path):
    root = _tree(tmp_path, ideas_json=True)
    src = root / "campaigns" / "fp8-2000" / "ideas.json"
    dest_dir = root / "campaigns" / "ideas-catalog"
    dest_dir.mkdir(parents=True)
    src.replace(dest_dir / "ideas.json")
    catalog = load_catalog(root=root)
    assert catalog["questions"][0]["text_source"] == "ideas.json"
    assert catalog["files"]["ideas"].endswith("ideas-catalog/ideas.json")


def test_parse_ideas_markdown_helper():
    assert parse_ideas.__doc__
