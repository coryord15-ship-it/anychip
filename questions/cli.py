"""CLI: anychip questions expand|list|stats --format <f>."""
from __future__ import annotations

import argparse
import json
import sys

from questions.catalog import load_catalog
from questions.expand import expand_all, expand_format, write_expansion
from questions.ledger import build_ledger, write_ledger
from questions.scheduler import gemm_filter_report, question_axis_plan
from questions.walls import resolve_fp8_blocked


def _print_source(catalog):
    if catalog.get("source") == "derived":
        prov = catalog.get("tag_provenance") or {}
        print(
            "source: DERIVED tags "
            f"({prov.get('tagger_version')}, GRID-RULES sha "
            f"{(prov.get('grid_rules_sha256') or '')[:12]})"
        )
        designed = prov.get("designed_counts") or {}
        derived_counts = prov.get("derived_counts") or {}
        for tag in designed:
            print(
                f"tag {tag}: derived {derived_counts.get(tag, 0)} "
                f"vs designed {designed[tag]}"
            )
    elif catalog.get("fixture"):
        print("source: FIXTURE DATA (committed catalog is incomplete)")
    else:
        print("source: committed catalog")
    for item in catalog.get("missing") or []:
        print(f"missing: {item}")
    print(f"questions: {catalog['n']}")
    print(f"type-specific review: {catalog.get('n_review', 0)}")
    for qid in (catalog.get("review_ids") or [])[:20]:
        print(f"  review {qid}")
    if (catalog.get("n_review") or 0) > 20:
        print(f"  ... {catalog['n_review'] - 20} more")
    print("tags: " + ", ".join(
        f"{k} {v}" for k, v in (catalog.get("tag_counts") or {}).items()))
    print(f"batch-pointer ledger rows: {catalog.get('batch_pointer_rows')}")


def cmd_expand(args):
    catalog = load_catalog()
    if args.format:
        expansion = expand_format(args.format, catalog=catalog)
        payload = {
            "source": catalog["source"],
            "label": catalog.get("label"),
            "format": expansion["format"],
            "n": expansion["n"],
            "verification": "UNVERIFIED",
            "questions": expansion["questions"] if args.json else None,
        }
        if args.out:
            write_expansion({
                "source": catalog["source"],
                "label": catalog.get("label"),
                "n_formats": 1,
                "n_instances": expansion["n"],
                "per_format": {expansion["format"]: expansion["n"]},
                "sets": {expansion["format"]: expansion},
                "tag_counts": catalog["tag_counts"],
                "batch_pointer_rows": catalog["batch_pointer_rows"],
            }, args.out)
            ledger = build_ledger(expansion["format"], catalog=catalog,
                                  expansion=expansion)
            write_ledger(ledger, args.out)
        if args.json:
            print(json.dumps({
                "source": catalog["source"],
                "label": catalog.get("label"),
                "format": expansion["format"],
                "n": expansion["n"],
                "verification": "UNVERIFIED",
                "questions": expansion["questions"],
            }, indent=2, sort_keys=True))
        else:
            _print_source(catalog)
            print(f"format: {expansion['format']}")
            print(f"expanded: {expansion['n']}")
            print("verification: UNVERIFIED")
            if expansion.get("accuracy_only"):
                print("accuracy-only: yes")
            if not expansion.get("gemm"):
                print("gemm cells: none (non-GEMM type)")
        return 0

    expansion = expand_all(catalog=catalog)
    if args.out:
        write_expansion(expansion, args.out)
        for name, payload in expansion["sets"].items():
            ledger = build_ledger(name, catalog=catalog, expansion=payload)
            write_ledger(ledger, args.out)
    if args.json:
        print(json.dumps({
            "source": expansion["source"],
            "label": expansion.get("label"),
            "n_formats": expansion["n_formats"],
            "n_instances": expansion["n_instances"],
            "per_format": expansion["per_format"],
            "verification": "UNVERIFIED",
        }, indent=2, sort_keys=True))
    else:
        _print_source(catalog)
        print(f"formats: {expansion['n_formats']}")
        print(f"instances: {expansion['n_instances']}")
        print("per-format counts (from the expander):")
        for name, n in expansion["per_format"].items():
            print(f"  {name}: {n}")
        print("verification: UNVERIFIED")
    return 0


def cmd_list(args):
    catalog = load_catalog()
    if not args.format:
        print("anychip questions list: --format is required", file=sys.stderr)
        return 2
    expansion = expand_format(args.format, catalog=catalog)
    if args.json:
        print(json.dumps(expansion, indent=2, sort_keys=True))
        return 0
    _print_source(catalog)
    print(f"format: {expansion['format']}  n={expansion['n']}")
    limit = args.limit
    rows = expansion["questions"]
    if limit is not None:
        rows = rows[:limit]
    for item in rows:
        note = item.get("adaptation_note") or ""
        print(
            f"{item['id']} | {item['family']} | {item['tag']} | "
            f"{item['mode']} | {item['text'][:120]}"
            + (f" | {note}" if note else "")
        )
    if limit is not None and expansion["n"] > limit:
        print(f"... {expansion['n'] - limit} more")
    return 0


def cmd_stats(args):
    catalog = load_catalog()
    filt = gemm_filter_report()
    walls = resolve_fp8_blocked()
    if args.format:
        expansion = expand_format(args.format, catalog=catalog)
        payload = {
            "source": catalog["source"],
            "label": catalog.get("label"),
            "format": expansion["format"],
            "n": expansion["n"],
            "n_skipped": expansion["n_skipped"],
            "accuracy_only": expansion["accuracy_only"],
            "gemm": expansion["gemm"],
            "tag_counts": catalog["tag_counts"],
            "missing": catalog.get("missing"),
            "gemm_filter": filt,
            "fp8_blocked": {
                "n_blocked": walls["n_blocked"],
                "n_path": walls["n_path"],
                "n_wall": walls["n_wall"],
            },
            "verification": "UNVERIFIED",
        }
        if args.json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            _print_source(catalog)
            print(f"format: {expansion['format']}")
            print(f"asked: {expansion['n']}")
            print(f"skipped: {expansion['n_skipped']}")
            print("answered: 0")
            print("wall: 0" if expansion["format"] not in ("fp8_e4m3", "fp8_e5m2")
                  else f"fp8 former-BLOCKED walls: {walls['n_wall']}  paths: {walls['n_path']}")
            print("verification: UNVERIFIED")
            print(
                f"GEMM filter removed {filt['cells_removed']} cells "
                f"({filt['n_nongemm_types']} non-GEMM types); "
                f"{filt['cells_after']} GEMM cells remain"
            )
        return 0

    expansion = expand_all(catalog=catalog)
    payload = {
        "source": catalog["source"],
        "label": catalog.get("label"),
        "catalog_n": catalog["n"],
        "n_formats": expansion["n_formats"],
        "n_instances": expansion["n_instances"],
        "n_instances_dtype": expansion.get("n_instances_dtype"),
        "n_grid_families": expansion.get("n_grid_families"),
        "instance_math": expansion.get("instance_math"),
        "n_review": catalog.get("n_review"),
        "review_ids": catalog.get("review_ids"),
        "per_format": expansion["per_format"],
        "tag_counts": catalog["tag_counts"],
        "missing": catalog.get("missing"),
        "batch_pointer_rows": catalog["batch_pointer_rows"],
        "gemm_filter": filt,
        "fp8_blocked": {
            "n_blocked": walls["n_blocked"],
            "n_path": walls["n_path"],
            "n_wall": walls["n_wall"],
        },
        "verification": "UNVERIFIED",
        "question_axis_cells": expansion.get("n_instances_dtype"),
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    _print_source(catalog)
    print(f"formats: {expansion['n_formats']}")
    print(f"instances: {expansion['n_instances']}")
    print(f"dtype instances: {expansion.get('n_instances_dtype')}")
    print(f"grid families: {expansion.get('n_grid_families')}")
    print(f"instance math: {expansion.get('instance_math')}")
    print("per-format counts (from the expander):")
    for name, n in expansion["per_format"].items():
        print(f"  {name}: {n}")
    print(
        f"GEMM filter removed {filt['cells_removed']} cells "
        f"({', '.join(filt['nongemm_types'])}); "
        f"{filt['cells_after']} GEMM cells remain of {filt['cells_before']}"
    )
    print(
        f"FP8 former BLOCKED rows: {walls['n_blocked']} "
        f"(path {walls['n_path']}, wall {walls['n_wall']})"
    )
    print("verification: UNVERIFIED")
    # Dry-run axis summary without running cells.
    plan = question_axis_plan(catalog=catalog)
    print(f"question axis cells: {plan['n_cells']}")
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(prog="anychip questions")
    ap.add_argument("action", choices=("expand", "list", "stats"))
    ap.add_argument("--format", default=None,
                    help="registry format name (fp16, fp8_e4m3, int8, ...)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)
    if args.action == "expand":
        return cmd_expand(args)
    if args.action == "list":
        return cmd_list(args)
    return cmd_stats(args)


if __name__ == "__main__":
    sys.exit(main())
