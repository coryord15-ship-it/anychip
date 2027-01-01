"""Resolve FP8 campaign BLOCKED rows to a run path or a recorded wall.

BLOCKED is not a Phase 12 status. Each of the 183 former BLOCKED
rows gets native/built/emulated, or a wall result with its reason.
"""
from __future__ import annotations

from questions.catalog import parse_ledger
from questions.paths import repo_root

RUN_PATHS = ("native", "built", "emulated")


def _lower(text):
    return (text or "").lower()


def resolve_blocked_row(row):
    """Return a resolution dict for one former BLOCKED ledger row."""
    reason = row.get("ledger_text") or row.get("reason") or ""
    low = _lower(reason)
    qid = row.get("id")

    def wall(extra=None):
        return {
            "id": qid,
            "family": row.get("family"),
            "former_status": "BLOCKED",
            "run_path": None,
            "result": "wall",
            "status": "QUEUED",
            "wall_reason": extra or reason,
            "verification": "UNVERIFIED",
        }

    def path(run_path, note=None):
        return {
            "id": qid,
            "family": row.get("family"),
            "former_status": "BLOCKED",
            "run_path": run_path,
            "result": None,
            "status": "QUEUED",
            "wall_reason": None,
            "path_note": note or reason,
            "verification": "UNVERIFIED",
        }

    scope_needles = (
        "power-cap", "power cap", "fan-curve", "fan-policy",
        "clock locking", "voltage change", "clock-offset",
        "locked clocks", "profile change", "power-cap/profile",
        "power tests only when",
    )
    if any(n in low for n in scope_needles):
        return wall(
            "wall: profile/power/clock change is outside job scope; "
            + reason
        )

    if "windows boot" in low:
        return wall("wall: Windows boot is not available to this job; " + reason)

    if "second machine" in low or "network link" in low:
        return wall("wall: second machine / network link is not available; " + reason)

    if "second discrete gpu" in low or "second identical gpu" in low:
        return wall("wall: second discrete GPU is not available; " + reason)

    if "interactive desktop" in low:
        return wall("wall: interactive desktop session is not available; " + reason)

    if "igpu fp16 gemm kills" in low or "no igpu compute vehicle" in low:
        return wall("wall: iGPU compute vehicle crashes on this stack; " + reason)

    if "5700" in low:
        return path(
            "emulated",
            "emulated path: RX 5700 XT legs run through the project's "
            "emulated paths only; " + reason,
        )

    built_needles = (
        "hipblaslt.h", "development headers", "build/install",
        "builds-not-present", "custom shader harness is built",
        "sanitizer/debug", "statically-linked build",
        "nightly/pr-head", "source build",
    )
    if any(n in low for n in built_needles):
        return path(
            "built",
            "built path: compile or install the missing piece, then run; "
            + reason,
        )

    if "vulkan" in low:
        return path(
            "emulated",
            "emulated path: Vulkan FP8 entry point is missing; "
            "software/emulation lane can still pose the question; "
            + reason,
        )

    if "slow_conv2d" in low or "no fp8 convolution" in low:
        return path(
            "emulated",
            "emulated path: no FP8 conv in this stack; " + reason,
        )

    # Missing vehicle / harness / model: emulation can still pose
    # accuracy questions; serving/multi-device vehicles stay walls
    # when the reason names a missing second device (handled above).
    vehicle_needles = (
        "no vehicle", "none exists", "none servable", "not offered",
        "no fake-quant", "no conversion-mode", "no fine-tune",
        "does not fit", "no fp8", "unmeasurable", "no engine",
        "no preempt", "never modelled", "never modeled",
        "no special-token", "no mixed code",
    )
    if any(n in low for n in vehicle_needles):
        return path(
            "emulated",
            "emulated path: missing vehicle recorded; emulation can "
            "still pose the accuracy form of the question; " + reason,
        )

    return wall(reason or "wall: former BLOCKED row with no remaining path")


def resolve_fp8_blocked(*, root=None, ledger_rows=None):
    root = root or repo_root()
    if ledger_rows is None:
        ledger_rows = parse_ledger(root / "campaigns" / "fp8-2000" / "LEDGER.md")
    blocked = [r for r in ledger_rows if r.get("campaign_status") == "BLOCKED"]
    resolved = [resolve_blocked_row(r) for r in blocked]
    return {
        "n_blocked": len(blocked),
        "n_resolved": len(resolved),
        "n_path": sum(1 for r in resolved if r.get("run_path") in RUN_PATHS),
        "n_wall": sum(1 for r in resolved if r.get("result") == "wall"),
        "rows": resolved,
        "policy": "BLOCKED is not a status; walls are results",
    }
