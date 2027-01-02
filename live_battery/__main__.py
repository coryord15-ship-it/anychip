"""Run the live battery with the current interpreter.

    python -m live_battery --live --catalog planned --device gpu0 --out DIR
"""
from __future__ import annotations

import json
import sys

from live_battery.blas import ensure_hipblaslt_workspace
from live_battery.preflight import format_preflight, probe_torch


def main(argv=None):
    # Set before torch import. PyTorch reads this env var in KiB.
    ensure_hipblaslt_workspace()
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--preflight" in argv:
        report = probe_torch()
        sys.stdout.write(format_preflight(report))
        sys.stdout.write(json.dumps(report, sort_keys=True) + "\n")
        return 0 if report.get("ok") else 2
    report = probe_torch()
    sys.stdout.write(format_preflight(report))
    if not report.get("ok"):
        return 2
    import battery_scheduler
    if "--live" not in argv:
        argv = ["--live", *argv]
    return battery_scheduler.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
