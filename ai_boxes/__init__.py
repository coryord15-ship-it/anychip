"""Phase 11 AI boxes and Macs.

Adapters cover Apple/Metal, Strix Halo (ROCm + Vulkan), and DGX Spark
(CUDA). Twelve battery families have CPU-testable harness skeletons.
Fixture files are labelled FIXTURE DATA. BLOCKED is not a status.
Every row stays UNVERIFIED until a live run. Kernel-bench TF/TOPS
stay separate from real-generation tok/s.
"""
from __future__ import annotations

from ai_boxes.families import FAMILIES, FAMILY_TITLES  # noqa: F401
from ai_boxes.report import report_card, report_card_section, system_section  # noqa: F401
from ai_boxes.scheduler import ai_box_cells, register_with_scheduler

register_with_scheduler()
