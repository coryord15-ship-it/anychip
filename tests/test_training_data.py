"""training-data is reference material and stays out of test collection."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "training-data"


def test_engine_does_not_load_training_data():
    roots = [
        ROOT / "live_battery",
        ROOT / "tests",
        ROOT / ".github",
        ROOT / "pr_guard",
    ]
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
        ".glsl", ".spvasm", ".txt", ".csv", ".cu", ".json", ".jsonl", ".spv",
    }
    existing_binaries = {
        "training-data/harness_pack/files/vulkan/batchA/q6k_blk.bin",
        "training-data/harness_pack/files/vulkan/batchA/q4k_blk.bin",
    }
    bad = []
    for path in DATA.rglob("*"):
        if not path.is_file():
            continue
        rel = str(path.relative_to(ROOT))
        if path.suffix.lower() not in allowed and rel not in existing_binaries:
            bad.append(str(path.relative_to(ROOT)))
        if path.stat().st_mode & 0o111:
            bad.append(str(path.relative_to(ROOT)) + " executable")
    assert bad == []


def test_training_data_inventory_counts():
    files = [path for path in DATA.rglob("*") if path.is_file()]
    assert (DATA / "INVENTORY.md").is_file()
    assert (DATA / "inventory.csv").is_file()
    assert (DATA / "REDACTIONS.md").is_file()
    assert len(files) == 4509
    text = (DATA / "INVENTORY.md").read_text(encoding="utf-8")
    assert "Source files: 4,506" in text
    assert "4410" in text
    programs = [
        line for line in text.splitlines()
        if line.startswith("| ") and not line.startswith("| Program") and not line.startswith("| ---")
    ]
    assert len(programs) == 40
