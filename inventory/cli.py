"""CLI for `anychip inventory`."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from inventory.cards import write_cards
from inventory.collect import collect_inventory, diff_inventories, write_inventory
from inventory.run import plan_runs
from inventory.select import resolve_selection


def format_table(report):
    lines = ["AnyChip inventory"]
    if report.get("fixture"):
        lines.append("source: fixture (FIXTURE DATA - not a real measurement)")
    else:
        lines.append("source: live adapters + sysfs")
    lines.append(
        f"{'CLASS':<12} {'STATUS':<14} {'ARCH':<10} {'PCI':<14} "
        f"{'ALIASES':<16} NAME")
    for dev in report.get("devices") or []:
        aliases = ",".join(
            a for a in (dev.get("aliases") or [])
            if a in ("cpu", "igpu", "gpu0", "gpu1", "gpu2", "npu0", "npu")
            or str(a).startswith("gpu") or str(a).startswith("npu")
            or str(a).startswith("cpu")
        ) or ",".join((dev.get("aliases") or [])[:2])
        lines.append(
            f"{(dev.get('class') or '-'):<12} "
            f"{(dev.get('status') or '-'):<14} "
            f"{(dev.get('arch') or '-'):<10} "
            f"{(dev.get('pci') or '-'):<14} "
            f"{aliases:<16} "
            f"{dev.get('name') or dev.get('stable_id')}"
        )
        lines.append(f"  id: {dev.get('stable_id')}")
        if dev.get("family"):
            lines.append(f"  family: {dev.get('family')}")
        if dev.get("shader_engines") is not None:
            lines.append(
                f"  topology: {dev.get('shader_engines')} x "
                f"{dev.get('shader_arrays_per_engine')} x "
                f"{dev.get('compute_units_per_shader_array')} "
                f"= {dev.get('enabled_cus')} CU (driver)")
        if dev.get("status") != "available":
            lines.append(
                f"  wall: {dev.get('status')} "
                f"{dev.get('status_reason') or ''}".rstrip())
    lines.append("")
    lines.append(f"devices: {report.get('n_devices')}")
    lines.append("BLOCKED is not a status.")
    diff = report.get("diff")
    if diff:
        lines.append("diff:")
        for row in diff.get("changed") or []:
            lines.append(
                f"  changed {row.get('stable_id')}: {row.get('changes')}")
        for row in diff.get("added") or []:
            lines.append(f"  added {row.get('stable_id')} ({row.get('status')})")
        for row in diff.get("removed") or []:
            lines.append(f"  removed {row.get('stable_id')} ({row.get('status')})")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="anychip inventory",
                                 description="System inventory of every chip")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--out", default=None,
                    help="write inventory.json (and cards if --cards)")
    ap.add_argument("--fixtures", default=None,
                    help="inventory fixture JSON labelled FIXTURE DATA")
    ap.add_argument("--diff", default=None,
                    help="previous inventory.json to diff against")
    ap.add_argument("--device", default=None,
                    help="stable id or alias (gpu0, igpu, npu0, cpu)")
    ap.add_argument("--class", dest="device_class", default=None,
                    help="cpu, gpu, igpu, dgpu, npu, soc-unified, other")
    ap.add_argument("--system", action="store_true",
                    help="select every device")
    ap.add_argument("--concurrent", action="store_true",
                    help="with --system, plan concurrent runs + interference")
    ap.add_argument("--dry-run", action="store_true",
                    help="plan runs without executing probes")
    ap.add_argument("--cards", action="store_true",
                    help="write per-device cards and a system summary")
    args = ap.parse_args(argv)

    report = collect_inventory(fixtures=args.fixtures)
    if args.diff:
        previous = json.loads(Path(args.diff).read_text(encoding="utf-8"))
        report["diff"] = diff_inventories(previous, report)
    selection = None
    if args.device or args.device_class or args.system or args.dry_run:
        selection = resolve_selection(
            report, device=args.device, device_class=args.device_class,
            system=args.system or not (args.device or args.device_class))
        if selection.get("missing"):
            print(f"anychip inventory: unknown device {args.device!r}",
                  file=sys.stderr)
            return 2
        if args.device or args.device_class:
            report = dict(report)
            report["devices"] = selection["selected"]
            report["n_devices"] = len(selection["selected"])
        if args.dry_run or args.system or args.concurrent:
            report["plan"] = plan_runs(
                report if not selection else {
                    **report, "devices": selection["selected"]},
                selection, concurrent=args.concurrent, dry_run=True)

    out_dir = None
    if args.out:
        out_path = Path(args.out)
        if out_path.suffix.lower() == ".json":
            write_inventory(report, out_path)
            out_dir = out_path.parent
        else:
            out_dir = out_path
            write_inventory(report, out_dir / "inventory.json")
    if args.cards:
        write_cards(report, out_dir or Path("inventory-cards"))

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, default=str))
    else:
        sys.stdout.write(format_table(report))
        if report.get("plan"):
            plan = report["plan"]
            print(
                f"plan: mode={plan.get('mode')} serial={plan.get('serial')} "
                f"concurrent={plan.get('concurrent')} "
                f"devices={plan.get('n_devices')} dry_run={plan.get('dry_run')}")
            for dev in plan.get("devices") or []:
                print(
                    f"  {dev.get('stable_id')} class={dev.get('class')} "
                    f"families={','.join(dev.get('families') or []) or '-'}")
            if plan.get("interference"):
                print("  interference family recorded "
                      "(shared power/thermal/PCIe/memory bandwidth)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
