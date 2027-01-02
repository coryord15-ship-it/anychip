"""MCP / JSON-CLI tool handlers. Testable without the mcp package.

Every handler returns a JSON object stamped with driver metadata.
Handlers never print signing keys, never post upstream, and never
issue human-confirmation tokens.
"""
from __future__ import annotations

import io
import json
import os
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from driver.metadata import stamp_record
from driver.redact import contains_secret, redact_secrets
from driver.safety import SafetyError, gate_destructive, gate_live, refuse_network_post
from driver.schema import TOOL_DESCRIPTIONS, TOOL_SCHEMAS

TOOL_NAMES = (
    "inventory",
    "plan",
    "run",
    "report",
    "verify",
    "submit",
    "ids_resolve",
    "fixpack",
    "chip_init",
    "coverage",
    "validate",
    "compare",
    "deps_check",
    "deps_install",
)

CATALOGS = (
    "fake",
    "planned",
    "questions",
    "dtype-matrix",
    "ai-boxes",
    "gpu-probes",
    "platform-probes",
)

FIXTURE_IDS = "tests/fixtures/ids"


def repo_root():
    env = os.environ.get("ANYCHIP_ROOT")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent.parent


def _agent(args):
    args = args or {}
    return args.get("agent_name"), args.get("agent_version")


def _ok(tool, result, args, *, dry_run=None):
    name, ver = _agent(args)
    payload = {
        "ok": True,
        "tool": tool,
        "result": redact_secrets(result),
    }
    if dry_run is not None:
        payload["dry_run"] = bool(dry_run)
    stamped = stamp_record(payload, agent_name=name, agent_version=ver)
    if contains_secret(stamped):
        raise RuntimeError("signing key material leaked into tool output")
    blob = json.dumps(stamped, default=str)
    if "BLOCKED" in blob and '"status": "BLOCKED"' in blob:
        raise RuntimeError("BLOCKED is not a status")
    return stamped


def _err(tool, message, args, *, code="error"):
    name, ver = _agent(args)
    payload = {
        "ok": False,
        "tool": tool,
        "error": str(message),
        "code": code,
    }
    return stamp_record(payload, agent_name=name, agent_version=ver)


def list_tools():
    tools = []
    for name in TOOL_NAMES:
        tools.append({
            "name": name,
            "description": TOOL_DESCRIPTIONS[name],
            "inputSchema": TOOL_SCHEMAS[name],
        })
    return tools


def _register_catalogs():
    try:
        import gpu_probes  # noqa: F401
    except ImportError:
        pass
    try:
        import platform_probes  # noqa: F401
    except ImportError:
        pass
    try:
        import questions  # noqa: F401
    except ImportError:
        pass
    try:
        import dtype_matrix  # noqa: F401
    except ImportError:
        pass
    try:
        import ai_boxes  # noqa: F401
    except ImportError:
        pass


def _axes_summary():
    from questions.catalog import load_catalog
    from questions.expand import expand_all
    from questions.scheduler import gemm_filter_report
    from dtype_matrix.scheduler import cell_counts as dtype_counts
    from dtype_matrix.scheduler import filter_report as dtype_filter
    from ai_boxes.families import FAMILIES
    from ai_boxes.scheduler import cell_counts as aibox_counts

    qcat = load_catalog()
    expansion = expand_all(catalog=qcat)
    questions = {
        "axis": "question",
        "source": qcat["source"],
        "label": qcat.get("label"),
        "n_cells": expansion["n_instances"],
        "per_format": expansion["per_format"],
        "verification": "UNVERIFIED",
        "gemm_filter": gemm_filter_report(),
    }
    if qcat.get("fixture") or qcat.get("label"):
        questions["label"] = qcat.get("label") or "FIXTURE DATA"
    dtype = {
        "axis": "dtype_matrix",
        "n_cells": dtype_counts()["n_cells"],
        "per_family": dtype_counts()["per_family"],
        "per_dtype": dtype_counts()["per_dtype"],
        "filter": dtype_filter(),
        "verification": "UNVERIFIED",
    }
    aibox = {
        "axis": "ai_boxes",
        "n_cells": aibox_counts()["n_cells"],
        "per_family": aibox_counts()["per_family"],
        "per_box": aibox_counts()["per_box"],
        "families": list(FAMILIES),
        "verification": "UNVERIFIED",
        "kernel_vs_workload": (
            "kernel TF/TOPS stay separate from real-generation tok/s"
        ),
    }
    return {
        "questions": questions,
        "dtype_matrix": dtype,
        "ai_boxes": aibox,
    }


def handle_inventory(args=None):
    args = dict(args or {})
    from inventory.collect import collect_inventory
    from inventory.run import plan_runs
    from inventory.select import resolve_selection

    report = collect_inventory(fixtures=args.get("fixtures"))
    selection = None
    device = args.get("device")
    device_class = args.get("device_class")
    system = bool(args.get("system"))
    dry_run = True if args.get("dry_run") is None else bool(args.get("dry_run"))
    if device or device_class or system or dry_run:
        selection = resolve_selection(
            report, device=device, device_class=device_class,
            system=system or not (device or device_class))
        if selection.get("missing"):
            return _err("inventory", f"unknown device {device!r}", args,
                        code="unknown_device")
        if device or device_class:
            report = dict(report)
            report["devices"] = selection["selected"]
            report["n_devices"] = len(selection["selected"])
        if dry_run or system or args.get("concurrent"):
            report["plan"] = plan_runs(
                report if not selection else {
                    **report, "devices": selection["selected"]},
                selection, concurrent=bool(args.get("concurrent")),
                dry_run=True)
    report["blocked_is_not_a_status"] = True
    try:
        from chip_layout.coverage import coverage_for_chip
        from chip_layout.identity import chip_id_for
        coverage_rows = []
        for dev in report.get("devices") or []:
            chip_id, _src, _raw = chip_id_for(dev)
            try:
                coverage_rows.append(coverage_for_chip(chip_id))
            except KeyError:
                continue
        if coverage_rows:
            report["coverage"] = coverage_rows
    except Exception:
        pass
    return _ok("inventory", report, args, dry_run=True)


def handle_plan(args=None):
    args = dict(args or {})
    _register_catalogs()
    import battery_scheduler as bs

    catalog = args.get("catalog") or "planned"
    if catalog not in CATALOGS:
        return _err("plan", f"unknown catalog {catalog!r}", args,
                    code="unknown_catalog")
    out = args.get("out") or tempfile.mkdtemp(prefix="anychip-plan-")
    seed = int(args.get("seed") or 1)
    argv = [
        "--dry-run", "--plan-only", "--catalog", catalog,
        "--out", str(out), "--seed", str(seed), "--json",
    ]
    if args.get("device"):
        argv.extend(["--device", str(args["device"])])
    if args.get("device_class"):
        argv.extend(["--class", str(args["device_class"])])
    if args.get("system"):
        argv.append("--system")
    if args.get("fixtures"):
        argv.extend(["--fixtures", str(args["fixtures"])])

    sink = io.StringIO()
    with redirect_stdout(sink), redirect_stderr(sink):
        rc = bs.main(argv)
    if rc != 0:
        return _err("plan", f"scheduler exited {rc}: {sink.getvalue()}", args,
                    code="plan_failed")
    out_path = Path(out)
    plan_file = out_path / "plan.json"
    device_plan = out_path / "device-plan.json"
    result = {
        "catalog": catalog,
        "out": str(out_path),
        "dry_run": True,
        "plan_only": True,
        "verification": "UNVERIFIED",
    }
    if plan_file.is_file():
        result["plan"] = json.loads(plan_file.read_text(encoding="utf-8"))
        result["n_cells"] = result["plan"].get("n_cells")
    if device_plan.is_file():
        result["device_plan"] = json.loads(
            device_plan.read_text(encoding="utf-8"))
    for extra, key in (
        ("question-axis.json", "questions"),
        ("dtype-matrix-axis.json", "dtype_matrix"),
        ("ai-boxes-axis.json", "ai_boxes"),
    ):
        path = out_path / extra
        if path.is_file():
            result[key] = json.loads(path.read_text(encoding="utf-8"))
    include_axes = True if args.get("include_axes") is None else bool(
        args.get("include_axes"))
    if include_axes:
        axes = _axes_summary()
        result.setdefault("questions", axes["questions"])
        result.setdefault("dtype_matrix", axes["dtype_matrix"])
        if "ai_boxes" in result and isinstance(result["ai_boxes"], dict):
            merged = dict(axes["ai_boxes"])
            merged.update(result["ai_boxes"])
            merged["kernel_vs_workload"] = axes["ai_boxes"]["kernel_vs_workload"]
            result["ai_boxes"] = merged
        else:
            result["ai_boxes"] = axes["ai_boxes"]
    if catalog == "planned":
        result["gemm_filter"] = bs.planned_catalog_filter_report()
    if args.get("device"):
        try:
            from chip_layout.coverage import coverage_for_chip
            from chip_layout.identity import chip_id_for
            from inventory.collect import collect_inventory
            from inventory.select import resolve_selection
            inventory = collect_inventory(fixtures=args.get("fixtures"))
            selection = resolve_selection(inventory, device=args.get("device"))
            if selection.get("selected"):
                chip_id, _s, _r = chip_id_for(selection["selected"][0])
                result["coverage"] = coverage_for_chip(chip_id)
        except Exception:
            pass
    return _ok("plan", result, args, dry_run=True)


def handle_run(args=None):
    args = dict(args or {})
    try:
        dry_run = gate_live(
            live=bool(args.get("live")),
            dry_run=args.get("dry_run") if "dry_run" in args else None,
        )
        destructive = gate_destructive(
            allow_destructive=bool(args.get("allow_destructive")),
            confirmation_token=args.get("confirmation_token"),
        )
    except SafetyError as exc:
        return _err("run", str(exc), args, code="safety")

    if destructive:
        from platform_probes.live_run import run_live
        family = args.get("family") or "error_recovery"
        device = args.get("device") or "gfx1201"
        out = args.get("out")
        bundle = run_live(
            family, device=device, out_dir=out, smoke=dry_run,
            allow_destructive=True)
        bundle["destructive"] = True
        bundle["human_confirmed"] = True
        return _ok("run", bundle, args, dry_run=dry_run)

    _register_catalogs()
    import battery_scheduler as bs

    catalog = args.get("catalog") or ("fake" if dry_run else "planned")
    out = args.get("out") or tempfile.mkdtemp(prefix="anychip-run-")
    argv = ["--catalog", catalog, "--out", str(out), "--json",
            "--seed", str(int(args.get("seed") or 1))]
    if dry_run:
        argv.append("--dry-run")
    else:
        argv.append("--live")
    if args.get("plan_only"):
        argv.append("--plan-only")
    if args.get("stop_after") is not None:
        argv.extend(["--stop-after", str(int(args["stop_after"]))])
    if args.get("device"):
        argv.extend(["--device", str(args["device"])])
    if args.get("fixtures"):
        argv.extend(["--fixtures", str(args["fixtures"])])
    if args.get("quick"):
        argv.append("--quick")
    if args.get("max_cells") is not None:
        argv.extend(["--max-cells", str(int(args["max_cells"]))])
    if args.get("formats"):
        argv.extend(["--formats", str(args["formats"])])
    sink = io.StringIO()
    with redirect_stdout(sink), redirect_stderr(sink):
        rc = bs.main(argv)
    if rc != 0:
        return _err("run", f"scheduler exited {rc}: {sink.getvalue()}", args,
                    code="run_failed")
    out_path = Path(out)
    from live_battery.hygiene import redact_obj, redact_text
    result = {
        "catalog": catalog,
        "out": redact_text(str(out_path)),
        "dry_run": dry_run,
        "live": not dry_run,
        "verification": "UNVERIFIED",
    }
    summary_path = out_path / "summary.json"
    if summary_path.is_file():
        result["summary"] = json.loads(summary_path.read_text(encoding="utf-8"))
        result["stage"] = result["summary"].get("stage")
        result["counts"] = result["summary"].get("counts")
        result["duration_s"] = result["summary"].get("duration_s")
        result["power_samples"] = result["summary"].get("power_samples")
    for name in ("plan.json", "eta.json", "stage0.json", "device-plan.json"):
        path = out_path / name
        if path.is_file() and name != "stage0.json":
            result[name.replace(".json", "").replace("-", "_")] = json.loads(
                path.read_text(encoding="utf-8"))
        elif path.is_file():
            stage0 = json.loads(path.read_text(encoding="utf-8"))
            # Keep stage 0 compact: drop per-format census bodies from
            # the CLI envelope; the file on disk still has the probe.
            result["stage0"] = {
                "job_id": stage0.get("job_id"),
                "dry_run": stage0.get("dry_run"),
                "validity": stage0.get("validity"),
                "census_source": (stage0.get("census") or {}).get(
                    "profile_sources"),
            }
    results_path = out_path / "results.jsonl"
    if results_path.is_file():
        n_results = 0
        n_walls = 0
        for line in results_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            n_results += 1
            row = json.loads(line)
            if row.get("status") == "wall":
                n_walls += 1
        result["n_results"] = n_results
        result["n_walls"] = n_walls
    return _ok("run", redact_obj(result), args, dry_run=dry_run)


def handle_report(args=None):
    args = dict(args or {})
    import report_card
    from inventory.cards import write_cards
    from inventory.collect import collect_inventory

    if args.get("system"):
        inventory = collect_inventory(
            fixtures=args.get("inventory_fixtures") or args.get("fixtures"))
        out = args.get("out") or tempfile.mkdtemp(prefix="anychip-report-")
        written = write_cards(inventory, out)
        result = {
            "system": written["system"],
            "devices": written["devices"],
            "written": written["written"],
            "out": str(out),
        }
        return _ok("report", result, args)
    device = args.get("device")
    if not device:
        return _err("report", "device is required unless system=true", args,
                    code="missing_device")
    try:
        report = report_card.build_report(
            device, fixtures=args.get("fixtures"))
    except (KeyError, ValueError) as exc:
        return _err("report", str(exc), args, code="unknown_device")
    if args.get("out"):
        report_card.write_reports(report, args["out"], formats=("md", "html"))
        report = dict(report)
        report["out"] = args["out"]
    return _ok("report", report, args)


def handle_verify(args=None):
    args = dict(args or {})
    from trust.attribution import check_attribution, live_inventory
    from trust.attribution import inventory_from_fixture
    from trust.bundle import read_json, verify_bundle
    from trust.counting import (
        COUNTING_BASIS,
        COUNTING_BASIS_ID,
        validate_throughput_records,
    )

    result = {
        "counting_basis": COUNTING_BASIS,
        "counting_basis_id": COUNTING_BASIS_ID,
        "problems": [],
    }
    records = []
    if args.get("bundle"):
        bundle = read_json(args["bundle"])
        verdict = verify_bundle(
            bundle, require_signature=not bool(args.get("allow_unsigned")))
        result["bundle"] = verdict
        records = list(bundle.get("records") or [])
        if bundle.get("attribution_wall"):
            result["problems"].append("bundle attribution_wall present")
        env_wall = (bundle.get("environment") or {}).get("attribution_wall")
        if env_wall:
            result["problems"].append("environment attribution_wall present")
    if args.get("records"):
        data = read_json(args["records"])
        if isinstance(data, list):
            records = data
        elif isinstance(data, dict):
            records = data.get("records") or data.get("rows") or [data]
    counting_problems = validate_throughput_records(records)
    result["counting_problems"] = counting_problems
    result["problems"].extend(counting_problems)

    if args.get("claim"):
        inventory = live_inventory()
        if args.get("inventory_fixtures"):
            inventory = inventory_from_fixture(args["inventory_fixtures"])
        attr = check_attribution(args["claim"], inventory)
        result["attribution"] = attr
        if not attr.get("ok"):
            result["problems"].append(
                attr.get("reason") or "attribution mismatch")
    elif records:
        for i, record in enumerate(records):
            if not isinstance(record, dict):
                continue
            claim = record.get("attribution")
            if not claim:
                continue
            inventory = live_inventory()
            attr = check_attribution(claim, inventory)
            if not attr.get("ok"):
                result["problems"].append(
                    f"records[{i}]: {attr.get('reason') or 'attribution mismatch'}")

    bundle_ok = True
    if "bundle" in result:
        bundle_ok = bool(result["bundle"].get("ok"))
    result["ok"] = bundle_ok and not result["problems"]
    result["kernel_vs_workload"] = (
        "kernel TF/TOPS stay separate from tok/s; units are not mixed"
    )
    return _ok("verify", result, args)


def handle_submit(args=None):
    args = dict(args or {})
    from trust.bundle import export_bundle, write_json
    from trust.private import enable_private

    if args.get("private"):
        enable_private()
    sign = True if args.get("sign") is None else bool(args.get("sign"))
    try:
        bundle = export_bundle(
            records_path=args.get("records"),
            samples_path=args.get("samples"),
            device=args.get("device"),
            sku_id=args.get("sku"),
            sclk_stamp=args.get("sclk"),
            sign=sign,
            key_path=args.get("key"),
            private=bool(args.get("private")),
            fixture=bool(args.get("fixture")),
            label=args.get("label"),
        )
        try:
            from inventory.collect import collect_inventory
            from chip_layout.identity import identity_facts
            inventory = collect_inventory()
            devices = inventory.get("devices") or []
            picked = None
            if args.get("device"):
                from inventory.select import resolve_selection
                selection = resolve_selection(inventory, device=args.get("device"))
                picked = (selection.get("selected") or [None])[0]
            elif devices:
                picked = devices[0]
            if picked:
                bundle["inventory_identity"] = identity_facts(picked)
        except Exception:
            bundle.setdefault("inventory_identity", {
                "device": args.get("device"),
                "sku": args.get("sku"),
            })
    except (ValueError, OSError, FileNotFoundError) as exc:
        return _err("submit", str(exc), args, code="submit_failed")
    name, ver = _agent(args)
    bundle = stamp_record(bundle, agent_name=name, agent_version=ver)
    bundle = redact_secrets(bundle)
    if contains_secret(bundle):
        return _err("submit", "refusing to emit signing key material", args,
                    code="secret_leak")
    out = args.get("out")
    written = None
    if out:
        write_json(out, bundle)
        written = str(out)
    result = {
        "bundle": bundle,
        "written": written,
        "environment_hash": bundle.get("environment_hash"),
        "result_hash": bundle.get("result_hash"),
        "public_key_id": bundle.get("public_key_id")
        or (bundle.get("signature") or {}).get("public_key_id"),
        "posted": False,
        "note": "submission bundle stays local; nothing posted to GitHub",
    }
    return _ok("submit", result, args)


def handle_ids_resolve(args=None):
    args = dict(args or {})
    from ids.resolve import resolve_inventory, resolve_query
    from inventory.collect import collect_inventory

    offline = True if args.get("offline") is None else bool(args.get("offline"))
    fixtures = args.get("fixtures")
    if offline and not fixtures:
        fixtures = str(repo_root() / FIXTURE_IDS)
    results = []
    if args.get("query"):
        results.append(resolve_query(
            args["query"], platform=args.get("platform"),
            fixtures=fixtures, offline=offline))
    if args.get("inventory") or args.get("inventory_fixtures"):
        inventory = collect_inventory(fixtures=args.get("inventory_fixtures"))
        results.extend(resolve_inventory(
            inventory, fixtures=fixtures, offline=offline))
    if not results:
        return _err("ids_resolve", "pass query or inventory=true", args,
                    code="missing_query")
    payload = results[0] if len(results) == 1 else {"results": results}
    if isinstance(payload, dict):
        payload = dict(payload)
        payload["never_auto_push"] = True
        payload["allowlisted"] = True
    return _ok("ids_resolve", payload, args)


def handle_fixpack(args=None):
    args = dict(args or {})
    from fixpacks.generate import DRAFT_MARK, generate_fixpack, list_findings

    if args.get("list") or not args.get("finding_id"):
        if args.get("list") or not args.get("finding_id"):
            rows = list_findings()
            return _ok("fixpack", {
                "findings": rows,
                "status": DRAFT_MARK,
                "posted": False,
            }, args)
    out = args.get("out")
    if not out:
        out = tempfile.mkdtemp(prefix="anychip-fixpack-")
    try:
        rec = generate_fixpack(args["finding_id"], out_dir=out)
    except KeyError as exc:
        return _err("fixpack", str(exc), args, code="unknown_finding")
    rec = dict(rec)
    rec["posted"] = False
    rec["status"] = DRAFT_MARK
    return _ok("fixpack", rec, args)


def handle_chip_init(args=None):
    args = dict(args or {})
    from chip_layout.scaffold import init_chip
    try:
        result = init_chip(
            device=args.get("device"),
            fixtures=args.get("fixtures"),
            dry_run=bool(args.get("dry_run")),
        )
    except (ValueError, KeyError) as exc:
        return _err("chip_init", str(exc), args, code="chip_init_failed")
    return _ok("chip_init", result, args)


def handle_coverage(args=None):
    args = dict(args or {})
    from chip_layout.coverage import coverage_for_chip
    chip_id = args.get("chip_id")
    if not chip_id:
        return _err("coverage", "chip_id required", args, code="missing_chip")
    try:
        result = coverage_for_chip(chip_id)
    except KeyError as exc:
        return _err("coverage", str(exc), args, code="unknown_chip")
    return _ok("coverage", result, args)


def handle_compare(args=None):
    args = dict(args or {})
    from unit_variation.ab_suggest import propose_experiments, write_chip_suggestions
    from unit_variation.compare import compare_chip
    chip_id = args.get("chip_id") or args.get("device")
    fixture = args.get("fixture")
    if not chip_id and not fixture:
        return _err("compare", "chip_id required", args, code="missing_chip")
    try:
        result = compare_chip(
            chip_id or "fixture", fixture=fixture, root=args.get("root"))
    except (KeyError, ValueError, OSError) as exc:
        return _err("compare", str(exc), args, code="unknown_chip")
    result = dict(result)
    result["ab_experiments"] = propose_experiments(result)
    if args.get("write_suggestions"):
        if fixture:
            return _err(
                "compare",
                "refusing to write fixture suggestions under chips/",
                args, code="fixture_write_refused")
        result["suggestions_written"] = write_chip_suggestions(
            result.get("chip_id") or chip_id, result)
    result["posted"] = False
    return _ok("compare", result, args)


def handle_validate(args=None):
    args = dict(args or {})
    from chip_layout.validate import validate_tree
    result = validate_tree(chip=args.get("chip"), base_ref=args.get("base"))
    if not result.get("ok"):
        return _err("validate", "; ".join(result.get("problems") or ["failed"]),
                    args, code="validate_failed")
    return _ok("validate", result, args)


def handle_deps_check(args=None):
    args = dict(args or {})
    from dependencies.check import check_deps
    try:
        result = check_deps(fixture=args.get("fixture"))
    except (ValueError, OSError) as exc:
        return _err("deps_check", str(exc), args, code="deps_check_failed")
    return _ok("deps_check", result, args)


def handle_deps_install(args=None):
    args = dict(args or {})
    from dependencies.install import plan_install
    try:
        dry_run = gate_live(
            live=bool(args.get("live")),
            dry_run=args.get("dry_run") if "dry_run" in args else None,
        )
        result = plan_install(
            fixture=args.get("fixture"),
            live=bool(args.get("live")),
            dry_run=dry_run,
        )
    except SafetyError as exc:
        return _err("deps_install", str(exc), args, code="safety")
    except (ValueError, OSError) as exc:
        return _err("deps_install", str(exc), args, code="deps_install_failed")
    result["network_used"] = False
    result["sudo_used"] = False
    return _ok("deps_install", result, args, dry_run=result.get("dry_run"))


HANDLERS = {
    "inventory": handle_inventory,
    "plan": handle_plan,
    "run": handle_run,
    "report": handle_report,
    "verify": handle_verify,
    "submit": handle_submit,
    "ids_resolve": handle_ids_resolve,
    "fixpack": handle_fixpack,
    "chip_init": handle_chip_init,
    "coverage": handle_coverage,
    "validate": handle_validate,
    "compare": handle_compare,
    "deps_check": handle_deps_check,
    "deps_install": handle_deps_install,
}


def call_tool(name, arguments=None):
    arguments = dict(arguments or {})
    if name in ("confirm", "issue_token", "confirm_issue"):
        return _err(name, "MCP cannot self-issue confirmation tokens",
                    arguments, code="safety")
    if name in ("post", "github_post", "upstream_post"):
        try:
            refuse_network_post(name)
        except SafetyError as exc:
            return _err(name, str(exc), arguments, code="safety")
    handler = HANDLERS.get(name)
    if handler is None:
        return _err(name, f"unknown tool {name!r}", arguments,
                    code="unknown_tool")
    try:
        return handler(arguments)
    except SafetyError as exc:
        return _err(name, str(exc), arguments, code="safety")
    except Exception as exc:  # noqa: BLE001 - tool boundary
        return _err(name, str(exc), arguments, code="handler_error")
