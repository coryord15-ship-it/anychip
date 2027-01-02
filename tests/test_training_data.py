"""training-data is reference material and stays out of test collection."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "training-data"


def test_engine_does_not_load_training_data():
    roots = [ROOT]
    patterns = (
        "training-data",
        "training_data",
    )
    hits = []
    for folder in roots:
        for path in folder.rglob("*"):
            if not path.is_file() or path.suffix not in {".py", ".yml", ".yaml", ".sh"}:
                continue
            if path.name in {"test_training_data.py", "test_pr_guard.py"}:
                continue
            if "training-data" in path.parts or ".git" in path.parts:
                continue
            if "pr_guard" in path.parts:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if not any(token in text for token in patterns):
                continue
            for line in text.splitlines():
                if "training-data" not in line and "training_data" not in line:
                    continue
                stripped = line.strip()
                if stripped.startswith("#"):
                    continue
                lowered = stripped.lower()
                if any(word in lowered for word in (
                    "import ", "exec(", "subprocess", "runpy", "open(",
                    "read_text", "spec_from_file_location",
                )):
                    hits.append(f"{path.relative_to(ROOT)}: {stripped}")
    assert hits == []


def test_training_data_file_types_and_mode():
    allowed = {
        ".py", ".md", ".cpp", ".c", ".h", ".sh", ".comp", ".js", ".bat", ".ps1",
        ".glsl", ".spvasm", ".txt", ".csv", ".cu", ".json", ".jsonl",
    }
    bad = []
    for path in DATA.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in allowed:
            bad.append(str(path.relative_to(ROOT)))
        if path.stat().st_mode & 0o111:
            bad.append(str(path.relative_to(ROOT)) + " executable")
    assert bad == []


def test_training_data_inventory_counts():
    files = [path for path in DATA.rglob("*") if path.is_file()]
    assert (DATA / "INVENTORY.md").is_file()
    assert (DATA / "inventory.csv").is_file()
    assert (DATA / "REDACTIONS.md").is_file()
    assert (DATA / "README.md").is_file()
    assert "never imported" in (DATA / "README.md").read_text(encoding="utf-8")
    assert not any(path.suffix.lower() in {".bin", ".spv"} for path in files)
    assert not (DATA / "remaining" / "joe-link").exists()
    muse = [path for path in (DATA / "muse-export").rglob("*") if path.is_file()]
    assert len(muse) == 96
    assert len(files) == 4095
    text = (DATA / "INVENTORY.md").read_text(encoding="utf-8")
    assert "Stored files now: 4095" in text
    assert "including 96 files under muse-export/" in text
    assert "Scripts still listed in inventory.csv and inventory-2.csv: 3804" in text
    programs = [
        line for line in text.splitlines()
        if line.startswith("| ") and not line.startswith("| Program") and not line.startswith("| ---")
    ]
    assert len(programs) == 33
