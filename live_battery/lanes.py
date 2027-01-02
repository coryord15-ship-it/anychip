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
