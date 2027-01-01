"""Phase 9 unit-to-unit variation and enabled-unit census.

Same-SKU samples carry clock, voltage, leakage proxy, and throughput.
Statistics are mean, sample stdev, min/max, and percentiles. The
enabled-unit census is read-only: rocminfo, KFD topology, DRM sysfs,
Vulkan, and CPU sysfs. No unlocking, flashing, register writes, or
clock/voltage changes.

BLOCKED is not a status. Fixture files are labelled FIXTURE DATA.
"""
from __future__ import annotations

from unit_variation.census import (  # noqa: F401
    EXPECTATIONS,
    census_device,
    score_census_fixture,
)
from unit_variation.common import (  # noqa: F401
    LIVE_COMMANDS,
    hash_serial,
    load_sample_set,
    sku_id_for_device,
)
from unit_variation.compare import compare_chip  # noqa: F401
from unit_variation.report import across_units_section, variation_section  # noqa: F401
from unit_variation.schema import (  # noqa: F401
    sanitize_sample,
    validate_sample,
)
from unit_variation.stats import summarize_samples  # noqa: F401
