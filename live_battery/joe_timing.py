"""Joe's census timing, copied from the archived census harness.

The archived script is reference only. This module is the runnable copy:
3 warm-ups, 7 reps, one event pair per rep, median. It does not import
or execute the archive.
"""
from __future__ import annotations

WARMUP = 3
REPS = 7


def joe_cell(cell):
    spec = dict(cell)
    spec["timing"] = "joe"
    return spec
