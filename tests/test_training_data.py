"""training-data is reference material and stays out of test collection."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "training-data"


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
