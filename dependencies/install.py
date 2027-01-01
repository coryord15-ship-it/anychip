"""Gap-only installer. Dry-run is the default.

No sudo or network action runs without an explicit live flag.
The check always runs first. Present pins are skipped.
"""
from __future__ import annotations

from dependencies.check import check_deps
from dependencies.load import load_manifest, repo_root
from driver.safety import SafetyError, gate_live


def plan_install(*, root=None, fixture=None, live=False, dry_run=None):
    dry = gate_live(live=live, dry_run=dry_run)
    report = check_deps(root=root, fixture=fixture)
    manifest = load_manifest(root or repo_root())
    by_id = {e["id"]: e for e in manifest["entries"]}
    actions = []
    skipped = []
    for row in report["entries"]:
        entry = by_id[row["id"]]
        install = entry.get("install") or {}
        if row["status"] == "present":
            skipped.append({
                "id": row["id"],
                "reason": "present and matches pin; skip",
            })
            continue
        if row["status"] == "needs-evidence" and row.get("present"):
            skipped.append({
                "id": row["id"],
                "reason": "present but UNPINNED / needs-evidence; no install",
            })
            continue
        if row["status"] not in ("missing", "wrong-version"):
            skipped.append({
                "id": row["id"],
                "reason": f"status {row['status']}; not a gap",
            })
            continue
        actions.append({
            "id": row["id"],
            "status": row["status"],
            "steps": list(install.get("steps") or []),
            "needs_network": bool(install.get("needs_network")),
            "needs_sudo": bool(install.get("needs_sudo")),
            "execute": (not dry),
        })
    executed = []
    if not dry:
        for action in actions:
            # Live still does not invent package commands that would
            # float pins. Record the planned steps as the owner action.
            executed.append({
                "id": action["id"],
                "executed": False,
                "reason": (
                    "live flag accepted; owner/Joe C6 pass runs the cited "
                    "install steps. This tree does not float packages."
                ),
                "steps": action["steps"],
            })
    return {
        "schema": "anychip.deps.install.v1",
        "dry_run": dry,
        "live": not dry,
        "check": report,
        "actions": actions,
        "skipped": skipped,
        "executed": executed,
        "network_used": False,
        "sudo_used": False,
        "note": (
            "Check runs first. Install covers gaps only. Dry-run is the "
            "default. No sudo or network without --live / live=true."
        ),
    }


def refuse_unflagged_live(live):
    if not live:
        raise SafetyError("install needs an explicit live flag")
