"""Copy runtime data into anychip_data when building a wheel or sdist."""
from __future__ import annotations

import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent
DATA_DIRS = ("specs", "chips", "campaigns/fp8-2000", "campaigns/picker-waves")
DATA_FILES = (
    "dtype_registry.json",
    "findings-ledger.json",
    "upstream.lock.json",
    "power_state_hold_grades.json",
)


def copy_data(dest_root: Path) -> None:
    dest_root.mkdir(parents=True, exist_ok=True)
    for rel in DATA_DIRS:
        src = ROOT / rel
        if not src.exists():
            continue
        target = dest_root / rel
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(src, target)
    for rel in DATA_FILES:
        src = ROOT / rel
        if src.is_file():
            target = dest_root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)


class BuildPy(build_py):
    def run(self):
        super().run()
        copy_data(Path(self.build_lib) / "anychip_data")


setup(cmdclass={"build_py": BuildPy})
