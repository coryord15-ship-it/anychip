"""Resumable soak over the full planned grid. Never posts results."""
from __future__ import annotations

import argparse
import json
import os
import signal
import time
from pathlib import Path

from live_battery.executors import code_sha, run_question
from live_battery.grid import coverage, plan_grid, uncovered_first

STOP_NAME = "STOP"


def _write(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _read(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def question_cells():
    from questions.catalog import load_catalog
    cells = []
    for question in load_catalog().get("questions") or []:
        cells.append({
            "id": "question/" + str(question.get("id")),
            "kind": "question",
            "question_id": question.get("id"),
            "tag": question.get("tag"),
            "text": question.get("text"),
            "applicability": question.get("applicability"),
            "family": question.get("family"),
            "processor": "gfx1201",
            "format": "fp16",
            "input_set": "normal",
            "backend": "torch",
            "code_sha": code_sha(question.get("tag")),
        })
    return cells


def campaign_cells(root=None):
    root = Path(root or Path(__file__).resolve().parents[1])
    cells = []
    for name in ("fp8-hammer", "packed-dot", "picker-waves", "fp8-2000"):
        if (root / "campaigns" / name).exists():
            cells.append(_campaign(name))
    if (root / "campaigns" / "sentinel-set.json").is_file():
        cells.append(_campaign("sentinel-set"))
    return cells


def _campaign(name):
    return {
        "id": "campaign/" + name,
        "kind": "campaign",
        "processor": "gfx1201",
        "format": "fp16",
        "input_set": "normal",
        "backend": "torch",
        "planned_status": "needs-executor",
        "run_path": "needs-executor",
        "reason": f"campaign {name} is queued for the soak lane",
        "code_sha": code_sha(name),
    }


def emulation_cells():
    try:
        from live_battery.emulate import EMULATED_FORMATS
    except Exception:
        return []
    return [{
        "id": "emulation/" + str(fmt),
        "kind": "emulation",
        "processor": "gfx1201",
        "format": fmt,
        "input_set": "normal",
        "backend": "torch",
        "planned_status": "needs-emulation",
        "run_path": "emulated",
        "reason": "emulation cell",
        "code_sha": code_sha("emulation"),
    } for fmt in EMULATED_FORMATS]


def build_queue(*, formats=None, processors=None, include_questions=True,
                cpu_flag_text=None):
    planned = plan_grid(
        processors=processors, formats=formats, cpu_flag_text=cpu_flag_text)
    for cell in planned:
        cell["code_sha"] = code_sha(cell.get("backend"))
    queue = list(planned)
    if include_questions:
        queue.extend(question_cells())
    queue.extend(campaign_cells())
    queue.extend(emulation_cells())
    queue.extend(program_cells(
        formats=formats, processors=processors, cpu_flag_text=cpu_flag_text))
    return queue


def _program_slug(name):
    chars = []
    for ch in str(name).lower():
        chars.append(ch if ch.isalnum() else "-")
    slug = "".join(chars).strip("-")
    while "--" in slug:
        slug = slug.replace("--", "-")
    return slug or "program"


def program_cells(*, formats=None, processors=None, cpu_flag_text=None, root=None):
    from live_battery.lanes import program_names
    planned = plan_grid(
        processors=processors, formats=formats, cpu_flag_text=cpu_flag_text)
    cells = []
    for name in program_names(root):
        slug = _program_slug(name)
        for cell in planned:
            row = dict(cell)
            row["kind"] = "program"
            row["program"] = name
            row["lane"] = name
            row["layout"] = row.get("layout") or "NN"
            row["id"] = "program/" + slug + "/" + cell["id"]
            row["code_sha"] = code_sha(name)
            if row.get("planned_status") != "not-applicable":
                row["planned_status"] = "needs-executor"
                row["run_path"] = "needs-executor"
                row["reason"] = (
                    f"program {name} is queued across the full grid and has no executor yet"
                )
            cells.append(row)
    return cells


def executor_todo(queue):
    from live_battery.executors import executor_for
    counts = {}
    missing = []
    for cell in queue:
        if cell.get("kind") != "question":
            continue
        from live_battery.executors import device_spec
        tag = cell.get("tag")
        if tag in ("FLOATSPEC", "HOME"):
            continue
        if executor_for({"tag": tag}) and device_spec({
            "id": cell.get("question_id"),
            "tag": tag,
            "text": cell.get("text"),
            "applicability": cell.get("applicability"),
        }):
            continue
        tag = cell.get("tag") or "untagged"
        counts[tag] = counts.get(tag, 0) + 1
        missing.append({"id": cell.get("question_id"), "tag": tag})
    return {
        "schema": "anychip.soak.executor-todo.v1",
        "counts_by_tag": counts,
        "n_questions": len(missing),
        "questions": missing,
    }


def run_cell(cell, *, runner=None):
    if cell.get("kind") == "question":
        from questions.catalog import load_catalog
        question = next(
            (row for row in load_catalog()["questions"]
             if str(row.get("id")) == str(cell.get("question_id"))),
            {"id": cell.get("question_id"), "tag": cell.get("tag")},
        )
        outcome = run_question(question, runner=runner)
        outcome["cell_id"] = cell["id"]
        return outcome
    if cell.get("kind") == "grid":
        return _run_grid_cell(cell, runner=runner)
    if cell.get("kind") == "program":
        from live_battery.program_executors import run_program
        outcome = run_program(cell, runner=runner)
        outcome["cell_id"] = cell["id"]
        outcome["program"] = cell.get("program")
        outcome["lane"] = cell.get("program")
        return outcome
    planned = cell.get("planned_status")
    status = planned if planned in (
        "needs-executor", "needs-emulation", "not-applicable") else "needs-executor"
    return {
        "cell_id": cell["id"],
        "status": status,
        "coverage_status": status,
        "run_path": cell.get("run_path"),
        "wall_reason": cell.get("reason") or "no executor for this combination yet",
        "metric": None,
    }


def _logged(cell, status, reason):
    return {
        "cell_id": cell["id"],
        "status": status,
        "coverage_status": status,
        "run_path": cell.get("run_path"),
        "wall_reason": reason,
        "metric": None,
        "processor": cell.get("processor"),
        "format": cell.get("format"),
        "input_set": cell.get("input_set"),
        "backend": cell.get("backend"),
        "lane": cell.get("backend"),
    }


def _run_grid_cell(cell, *, runner=None):
    processor = cell.get("processor")
    fmt = cell.get("format")
    inputs = cell.get("input_set")
    backend = cell.get("backend")
    planned = cell.get("planned_status")
    if planned == "not-applicable" or cell.get("run_path") == "not-applicable":
        return _logged(cell, "not-applicable", cell.get("reason"))
    if inputs not in (None, "normal"):
        return _logged(
            cell, "needs-executor",
            f"input set {inputs} is planned for {processor}/{fmt}/{backend} and has no generator yet")
    if processor == "cpu-9900x3d" and backend in ("torch-cpu", "numpy-openblas", "onednn"):
        from live_battery.cpu_lane import run_cpu_gemm
        outcome = run_cpu_gemm(
            fmt,
            backend=backend,
            pin=bool(cell.get("pin_ccd")) or os.environ.get("ANYCHIP_PIN_CCD") in ("1", "cache", "frequency"),
            ccd=os.environ.get("ANYCHIP_PIN_CCD") if os.environ.get("ANYCHIP_PIN_CCD") in ("cache", "frequency") else "cache",
        )
        outcome["cell_id"] = cell["id"]
        outcome["lane"] = backend
        outcome.setdefault("wall_reason", cell.get("reason"))
        return outcome
    if processor == "gfx1036" and backend == "torch":
        from live_battery.igpu_lane import run_igpu_gemm
        from live_battery.runner import import_torch
        outcome = run_igpu_gemm(import_torch(), fmt=fmt, processor=processor)
        outcome["cell_id"] = cell["id"]
        outcome["lane"] = backend
        return outcome
    if processor in ("gfx1201", "gfx1010") and backend == "torch" and runner is not None:
        spec = {
            "id": cell["id"],
            "format": fmt,
            "family": "pick_atlas",
            "layout": "NN",
        }
        outcome = dict(runner.run(spec, size=32, reps=5, stage=2))
        outcome["cell_id"] = cell["id"]
        outcome["lane"] = backend
        if outcome.get("status") == "emulated" and (outcome.get("emulation") or {}).get("verified"):
            outcome["coverage_status"] = "emulated"
            outcome["device_run"] = False
        elif outcome.get("status") == "ok":
            outcome["coverage_status"] = "measured"
            outcome["device_run"] = True
            outcome["device_cell_id"] = cell["id"]
        elif outcome.get("status") in ("needs-emulation", "not-applicable"):
            outcome["coverage_status"] = outcome.get("status")
        else:
            outcome["coverage_status"] = "wall"
            outcome["wall_reason"] = outcome.get("wall_reason") or cell.get("reason")
        return outcome
    status = planned if planned in (
        "needs-executor", "needs-emulation", "not-applicable") else "needs-executor"
    return _logged(cell, status, cell.get("reason") or "no executor for this combination yet")


def thermal_pause(hwmon, edge_c, junction_c, power_w):
    if not hwmon:
        return None
    from live_battery.sampler import read_hwmon_sample
    sample = read_hwmon_sample(hwmon)
    reasons = []
    if sample.get("temp_c") is not None and sample["temp_c"] >= edge_c:
        reasons.append(f"edge {sample['temp_c']}C >= {edge_c}C")
    if sample.get("temp_junction_c") is not None and sample["temp_junction_c"] >= junction_c:
        reasons.append(
            f"junction {sample['temp_junction_c']}C >= {junction_c}C")
    if sample.get("power_w") is not None and sample["power_w"] >= power_w:
        reasons.append(f"power {sample['power_w']}W >= {power_w}W")
    return "; ".join(reasons) if reasons else None


def soak_cycle(out_dir, queue, *, runner=None, max_cells=None, hwmon=None,
               edge_c=95.0, junction_c=105.0, power_w=400.0, cycle=1):
    out_dir = Path(out_dir)
    cycle_dir = out_dir / f"cycle-{cycle:04d}"
    cycle_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "state.json"
    state = _read(state_path, {}) or {}
    done = dict(state.get("done") or {})
    results_path = cycle_dir / "results.jsonl"
    rows = []
    if results_path.is_file():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            if line:
                rows.append(json.loads(line))
    done_this_cycle = [
        cell_id for cell_id, info in done.items()
        if info.get("cycle") == cycle
    ]
    order = uncovered_first(queue, done_this_cycle)
    ran = 0
    for cell in order:
        if (out_dir / STOP_NAME).exists():
            break
        paused = thermal_pause(hwmon, edge_c, junction_c, power_w)
        if paused:
            _write(out_dir / "heartbeat.json", {
                "cycle": cycle, "paused": paused, "done": len(done_this_cycle),
                "planned": len(queue),
            })
            break
        prior = done.get(cell["id"]) or {}
        if prior.get("cycle") == cycle and prior.get("code_sha") == cell.get("code_sha"):
            continue
        outcome = run_cell(cell, runner=runner)
        outcome["code_sha"] = cell.get("code_sha")
        outcome["processor"] = cell.get("processor")
        outcome["format"] = cell.get("format")
        outcome["input_set"] = cell.get("input_set")
        outcome["backend"] = cell.get("backend")
        outcome["kind"] = cell.get("kind")
        with results_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(outcome, sort_keys=True) + "\n")
        rows.append(outcome)
        done[cell["id"]] = {
            "cycle": cycle,
            "code_sha": cell.get("code_sha"),
            "status": outcome.get("coverage_status"),
        }
        ran += 1
        _write(state_path, {"cycle": cycle, "done": done})
        _write(out_dir / "heartbeat.json", {
            "cycle": cycle,
            "done": sum(1 for info in done.values() if info.get("cycle") == cycle),
            "planned": len(queue),
            "paused": None,
        })
        if max_cells is not None and ran >= max_cells:
            break
    grid_plan = [cell for cell in queue if cell.get("kind") == "grid"]
    grid_rows = [row for row in rows if row.get("kind") == "grid"]
    report = coverage(grid_plan, grid_rows)
    program_plan = [cell for cell in queue if cell.get("kind") == "program"]
    program_rows = [row for row in rows if row.get("kind") == "program"]
    program_report = coverage(program_plan, program_rows) if program_plan else None
    todo = executor_todo(queue)
    _write(cycle_dir / "coverage.json", report)
    if program_report is not None:
        _write(cycle_dir / "program-coverage.json", program_report)
    _write(cycle_dir / "executor-todo.json", todo)
    _write(cycle_dir / "comparison.json", side_by_side(grid_rows))
    lines = [
        f"# Soak cycle {cycle}",
        "",
        f"Coverage: {report['covered']} / {report['planned']} ({report['percent']:.2f}%)",
        "Coverage counts only measured native cells. Emulated cells are reported separately and are not native coverage.",
        f"computed: {report['status_counts'].get('computed', 0)}",
        f"needs-executor: {report['status_counts'].get('needs-executor', 0)}",
        f"needs-emulation: {report['status_counts'].get('needs-emulation', 0)}",
        f"Status counts: {json.dumps(report['status_counts'], sort_keys=True)}",
        "Program cells: " + (
            f"{program_report['planned']} planned, "
            + json.dumps(program_report.get("buckets") or {}, sort_keys=True)
            if program_report is not None else "0 planned"
        ),
        "measured: " + str((program_report or report).get("buckets", {}).get("measured", 0)),
        "emulated: " + str((program_report or report).get("buckets", {}).get("emulated", 0)),
        "impossible-with-reason: " + str((program_report or report).get("buckets", {}).get("impossible", 0)),
        "blocked-env: " + str((program_report or report).get("buckets", {}).get("blocked-env", 0)),
        "failed: " + str((program_report or report).get("buckets", {}).get("failed", 0)),
        "needs-input: " + str((program_report or report).get("buckets", {}).get("needs-input", 0)),
        "Counts per lane: " + json.dumps(
            {
                lane: bucket.get("planned", 0)
                for lane, bucket in (report.get("by_axis") or {}).get("lane", {}).items()
            },
            sort_keys=True,
        ),
        f"Executor todo: {todo['n_questions']}",
        "",
        "Coverage is the share of the planned grid that was measured on the native path.",
        "Computed, needs-executor, and needs-emulation are reported separately.",
        "Uncovered combinations run first.",
        "This run does not post.",
        "",
    ]
    (cycle_dir / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "STATUS.md").write_text("\n".join(lines), encoding="utf-8")
    (cycle_dir / "SUGGESTIONS.md").write_text(
        "# Soak cycle suggestions\n\nGenerated locally. Nothing was posted.\n\n"
        + f"- executor todo: {todo['n_questions']}\n"
        + f"- coverage: {report['percent']:.2f}%\n",
        encoding="utf-8",
    )
    if program_report is not None:
        report = dict(report)
        report["program_buckets"] = program_report.get("buckets")
        report["program_needs_executor"] = (program_report.get("buckets") or {}).get("needs-executor", 0)
        report["program_blocked"] = (program_report.get("buckets") or {}).get("blocked-env", 0)
        report["program_failed"] = (program_report.get("buckets") or {}).get("failed", 0)
    return report


def side_by_side(rows):
    grouped = {}
    for row in rows:
        key = "/".join((
            str(row.get("format")),
            str(row.get("input_set")),
            str(row.get("backend")),
        ))
        grouped.setdefault(key, {})[row.get("processor")] = {
            "status": row.get("coverage_status"),
            "metric": row.get("metric"),
            "reason": row.get("wall_reason"),
        }
    return {"schema": "anychip.soak.comparison.v1", "cells": grouped}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="anychip soak")
    parser.add_argument(
        "--out",
        default=str(Path.home() / ".anychip" / "soak"),
        help="output directory; default is ~/.anychip/soak, outside the repo",
    )
    parser.add_argument("--max-cells", type=int, default=None)
    parser.add_argument(
        "--formats", default=None,
        help="comma-separated formats; default is every GEMM registry format")
    parser.add_argument(
        "--cycles", type=int, default=None,
        help="stop after N cycles; default runs until STOP")
    parser.add_argument("--hwmon", default=None)
    parser.add_argument("--edge-c", type=float, default=95.0)
    parser.add_argument("--junction-c", type=float, default=105.0)
    parser.add_argument("--power-w", type=float, default=400.0)
    parser.add_argument(
        "--require-no-needs-executor",
        action="store_true",
        help="exit 1 if any planned cell is still needs-executor",
    )
    parser.add_argument(
        "--allow-blocked",
        action="store_true",
        help="with --require-no-needs-executor, do not fail on blocked-env or failed cells",
    )
    parser.add_argument(
        "--pin-ccd",
        nargs="?",
        const="cache",
        choices=("cache", "frequency"),
        default=None,
        help="pin each CPU cell to the X3D cache CCD or the frequency CCD, then restore affinity",
    )
    args = parser.parse_args(argv)
    if args.pin_ccd:
        os.environ["ANYCHIP_PIN_CCD"] = args.pin_ccd
    formats = None
    if args.formats:
        formats = [part.strip() for part in args.formats.split(",") if part.strip()]
    queue = build_queue(formats=formats, include_questions=True)
    stop = {"flag": False}

    def _handle(signum, frame):
        stop["flag"] = True

    previous = signal.signal(signal.SIGINT, _handle)
    cycle = 1
    try:
        while not stop["flag"]:
            if (Path(args.out) / STOP_NAME).exists():
                break
            report = soak_cycle(
                args.out, queue, max_cells=args.max_cells, hwmon=args.hwmon,
                edge_c=args.edge_c, junction_c=args.junction_c,
                power_w=args.power_w, cycle=cycle)
            print(
                f"cycle {cycle} coverage {report['covered']}/{report['planned']} "
                f"({report['percent']:.2f}%)")
            pending = (
                (report.get("buckets") or {}).get("needs-executor", 0)
                + int(report.get("program_needs_executor") or 0)
            )
            blocked = (
                (report.get("buckets") or {}).get("blocked-env", 0)
                + (report.get("buckets") or {}).get("failed", 0)
                + int(report.get("program_blocked") or 0)
                + int(report.get("program_failed") or 0)
            )
            if args.require_no_needs_executor and (pending or (blocked and not args.allow_blocked)):
                print(
                    f"needs-executor remains: {pending}; blocked-or-failed: {blocked}",
                    file=__import__("sys").stderr,
                )
                return 1
            if args.cycles is not None and cycle >= args.cycles:
                break
            if args.max_cells is not None:
                break
            cycle += 1
            state = _read(Path(args.out) / "state.json", {}) or {}
            state["done"] = {}
            state["cycle"] = cycle
            _write(Path(args.out) / "state.json", state)
    finally:
        signal.signal(signal.SIGINT, previous)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
