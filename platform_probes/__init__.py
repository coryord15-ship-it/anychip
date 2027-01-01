"""Phase 8 platform, power, and reliability probe families.

Each family is a battery catalog the scheduler can order. Harnesses
parse fixture or live-tool output and emit records with boundary
fields. Live GPU / storage / sensor runs are the owner's step; this
tree does not fabricate measurements. Fixture files are labelled
FIXTURE DATA.

BLOCKED is not a status. A missing tool or GPU is a recorded wall.
Destructive hang tests default off.
"""
from __future__ import annotations

from platform_probes.common import (  # noqa: F401
    FAMILIES,
    FAMILY_TITLES,
    LIVE_COMMANDS,
    RESULT_STATUSES,
    load_records,
    records_path_for,
)
from platform_probes.report import (  # noqa: F401
    PLATFORM_INTRO,
    attach_perf_per_watt,
    platform_section,
    power_map_from_records,
)
from platform_probes.scheduler import (  # noqa: F401
    platform_probe_cells,
    register_with_scheduler,
)

register_with_scheduler()
