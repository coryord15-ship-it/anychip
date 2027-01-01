"""Phase 12 question battery: catalog, expander, ledgers, scheduler axis.

The committed 2,000-question text and GRID-RULES were not in this
tree when the loader landed. Missing files fall back to FIXTURE DATA.
BLOCKED is not a status. Every row stays UNVERIFIED until a live run.
"""
from __future__ import annotations

from questions.catalog import load_catalog  # noqa: F401
from questions.expand import expand_all, expand_format  # noqa: F401
from questions.report import report_card_section, system_coverage  # noqa: F401
from questions.scheduler import (  # noqa: F401
    gemm_filter_report,
    question_cells,
    register_with_scheduler,
)

register_with_scheduler()
