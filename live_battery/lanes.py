"""Lane declarations. Every lane takes the full grid axes as parameters."""
from __future__ import annotations

from live_battery.grid import BACKENDS, INPUT_SETS, PROCESSORS, registry_formats

# "grid" means the lane accepts every value on that axis. A lane may name
# the backends it implements, but it must not narrow processor, format, or
# input set below the planned grid.
LANES = tuple(
    {
        "name": backend,
        "processors": "grid",
        "formats": "grid",
        "input_sets": "grid",
        "backends": (backend,),
    }
    for backend in BACKENDS
)


def program_names(root=None):
    """Program names from the training-data inventory. Reference only."""
    from pathlib import Path
    root = Path(root or Path(__file__).resolve().parents[1])
    path = root / "training-data" / "INVENTORY.md"
    if not path.is_file():
        return ()
    names = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| ") or line.startswith("| Program") or line.startswith("| ---"):
            continue
        name = line.strip("|").split("|")[0].strip()
        if name:
            names.append(name)
    return tuple(names)


def program_lanes(root=None):
    return tuple(
        {
            "name": name,
            "processors": "grid",
            "formats": "grid",
            "input_sets": "grid",
            "backends": "grid",
        }
        for name in program_names(root)
    )


def grid_axes():
    return {
        "processors": tuple(item["id"] for item in PROCESSORS),
        "formats": tuple(registry_formats()),
        "input_sets": tuple(INPUT_SETS),
        "backends": tuple(BACKENDS),
    }


def lane_axis_values(lane, axis):
    declared = lane.get(axis)
    if declared == "grid":
        return grid_axes()[axis]
    return tuple(declared or ())
