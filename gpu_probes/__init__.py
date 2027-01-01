"""Phase 6 non-AI GPU probe families.

Each family is a battery catalog the scheduler can order. Harnesses
parse fixture or live-tool output and emit records with boundary
fields. Live GPU runs are the owner's step; this tree does not
fabricate measurements. Fixture files are labelled FIXTURE DATA.

BLOCKED is not a status. A missing tool or GPU is a recorded wall.
Kernel microbenchmarks are never mixed with real-workload numbers.
"""
from __future__ import annotations

from gpu_probes.common import (  # noqa: F401
    FAMILIES,
    FAMILY_TITLES,
    LIVE_COMMANDS,
    RESULT_STATUSES,
    load_records,
    records_path_for,
)
from gpu_probes.report import (  # noqa: F401
    GRAPHICS_MEDIA_INTRO,
    apply_report_card_rows,
    report_card_rows,
)
from gpu_probes.scheduler import gpu_probe_cells, register_with_scheduler

register_with_scheduler()
