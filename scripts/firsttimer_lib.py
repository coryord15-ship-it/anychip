"""Flag parsing and summary writing for scripts/firsttimer.sh.

The shell script is the human entry point. This module keeps argument
parsing and the results files testable without a GPU.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def utc_now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace(
        "+00:00", "Z")


def utc_stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="scripts/firsttimer.sh",
        description=(
            "Human-launched AnyChip first-timer run. "
            "Writes summary.json, SUMMARY.md, and log.txt."
        ),
    )
    parser.add_argument(
        "--sha",
        default=None,
        help="commit that HEAD must equal (default: current HEAD)",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="device id or alias (default: first device from anychip inventory)",
    )
    parser.add_argument(
        "--no-live",
        action="store_true",
        help="skip the RUNBOOK live GPU sequence",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="results directory (default: results/first-timer/<UTC timestamp>)",
    )
    return parser


def parse_args(argv=None):
    return build_parser().parse_args(argv)


def first_device_id(inventory):
    """Return the first inventory device id, preferring a short alias."""
    devices = list((inventory or {}).get("devices") or [])
    if not devices:
        raise ValueError("inventory listed no devices")
    device = devices[0]
    aliases = [str(alias) for alias in (device.get("aliases") or [])]
    for alias in ("gpu0", "gpu1", "gpu2", "igpu", "npu0", "cpu"):
        if alias in aliases:
            return alias
    stable = device.get("stable_id")
    if stable:
        return str(stable)
    if aliases:
        return aliases[0]
    raise ValueError("first inventory device has no id")


def chip_fields(init_payload):
    """Read chip-id and folder path from anychip chip init --json."""
    if not isinstance(init_payload, dict):
        raise ValueError("chip init JSON is not an object")
    chip_id = init_payload.get("chip_id")
    path = init_payload.get("path")
    if not chip_id or not path:
        raise ValueError("chip init JSON missing chip_id or path")
    return str(chip_id), str(path)


def normalize_step(step):
    status = step.get("status")
    if status not in ("pass", "fail", "skipped"):
        raise ValueError(f"bad step status: {status!r}")
    return {
        "name": str(step.get("name") or ""),
        "cmd": str(step.get("cmd") or ""),
        "exit": step.get("exit"),
        "seconds": step.get("seconds"),
        "status": status,
        "note": str(step.get("note") or ""),
    }


def build_summary(*, sha, device, started, finished, steps):
    normalized = [normalize_step(step) for step in steps]
    failed = any(step["status"] == "fail" for step in normalized)
    return {
        "sha": sha,
        "device": device,
        "started": started,
        "finished": finished,
        "steps": normalized,
        "ok": not failed,
    }


def render_summary_md(summary):
    lines = [
        "AnyChip first-timer summary",
        "",
        f"SHA: {summary.get('sha')}",
        f"Device: {summary.get('device')}",
        f"Started: {summary.get('started')}",
        f"Finished: {summary.get('finished')}",
        f"Result: {'pass' if summary.get('ok') else 'fail'}",
        "",
        "Steps:",
    ]
    for step in summary.get("steps") or []:
        exit_code = step.get("exit")
        exit_text = "-" if exit_code is None else str(exit_code)
        seconds = step.get("seconds")
        seconds_text = "-" if seconds is None else str(seconds)
        lines.append(
            f"- {step.get('name')}: {step.get('status')} "
            f"(exit {exit_text}, {seconds_text} s)"
        )
        if step.get("cmd"):
            lines.append(f"  command: {step.get('cmd')}")
        if step.get("note"):
            lines.append(f"  note: {step.get('note')}")
    lines.extend([
        "",
        "Share SUMMARY.md and summary.json with your assistant.",
        "",
    ])
    return "\n".join(lines)


def write_summary(out_dir, summary):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "summary.json"
    md_path = out / "SUMMARY.md"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(render_summary_md(summary), encoding="utf-8")
    return summary_path, md_path


def main(argv=None):
    """Small CLI used by the shell script: parse, pick-device, write-summary."""
    parser = argparse.ArgumentParser(prog="firsttimer_lib")
    sub = parser.add_subparsers(dest="cmd", required=True)

    parse_p = sub.add_parser("parse")
    parse_p.add_argument("script_args", nargs=argparse.REMAINDER)

    pick = sub.add_parser("pick-device")
    pick.add_argument("inventory_json")

    chip = sub.add_parser("chip-fields")
    chip.add_argument("init_json")

    write = sub.add_parser("write-summary")
    write.add_argument("--out", required=True)
    write.add_argument("--sha", required=True)
    write.add_argument("--device", default="")
    write.add_argument("--started", required=True)
    write.add_argument("--finished", required=True)
    write.add_argument("--steps", required=True, help="path to steps JSON list")

    args = parser.parse_args(argv)
    if args.cmd == "parse":
        script_args = list(args.script_args or [])
        if script_args and script_args[0] == "--":
            script_args = script_args[1:]
        parsed = parse_args(script_args)
        print(f"SHA={parsed.sha or ''}")
        print(f"DEVICE={parsed.device or ''}")
        print(f"NO_LIVE={'1' if parsed.no_live else '0'}")
        print(f"OUT={parsed.out or ''}")
        return 0
    if args.cmd == "pick-device":
        inventory = json.loads(Path(args.inventory_json).read_text(encoding="utf-8"))
        print(first_device_id(inventory))
        return 0
    if args.cmd == "chip-fields":
        payload = json.loads(Path(args.init_json).read_text(encoding="utf-8"))
        chip_id, path = chip_fields(payload)
        print(f"CHIP_ID={chip_id}")
        print(f"CHIP_PATH={path}")
        return 0
    steps = json.loads(Path(args.steps).read_text(encoding="utf-8"))
    summary = build_summary(
        sha=args.sha,
        device=args.device,
        started=args.started,
        finished=args.finished,
        steps=steps,
    )
    write_summary(args.out, summary)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
