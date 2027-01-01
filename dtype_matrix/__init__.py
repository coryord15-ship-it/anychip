"""Phase 13 data-type matrix families.

Each family crosses the dtype registry. The Phase 12 per-type
applicability filter drops cells where the family does not apply.
Harnesses are CPU-testable. Fixture files are labelled FIXTURE DATA.
BLOCKED is not a status. Every row stays UNVERIFIED until a live run.
"""
from __future__ import annotations

from dtype_matrix.families import FAMILIES, FAMILY_TITLES  # noqa: F401
from dtype_matrix.report import report_card_section, system_section  # noqa: F401
from dtype_matrix.scheduler import dtype_matrix_cells, register_with_scheduler

register_with_scheduler()
