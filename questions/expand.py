"""Per-format question expander.

Counts come from this module. Estimates are never printed as counts.
Every expanded row stays UNVERIFIED until a live run.
"""
from __future__ import annotations

import json
from pathlib import Path

import dtype_registry

from questions.catalog import load_catalog
from questions.rules import format_profile, question_applies
from questions.walls import resolve_fp8_blocked

HOME_FORMATS = frozenset({"fp8_e4m3", "fp8_e5m2"})


def _entry_for(fmt, registry):
    for entry in registry["types"]:
        if entry["name"] == fmt or fmt in (entry.get("aliases") or []):
            return entry
        if entry["name"].lower() == str(fmt).lower():
            return entry
    aliases = {
        "fp8": "fp8_e4m3",
        "e4m3": "fp8_e4m3",
        "e5m2": "fp8_e5m2",
        "fp4": "fp4_e2m1",
        "fp6": "fp6_e3m2",
        "posit": "posit8",
        "lns": "lns16",
    }
    canon = aliases.get(str(fmt).lower())
    if canon:
        return _entry_for(canon, registry)
    return None


def expand_format(fmt, *, catalog=None, registry=None, device=None):
    catalog = catalog or load_catalog()
    registry = registry or dtype_registry.load_registry()
    entry = _entry_for(fmt, registry)
    if entry is None:
        raise KeyError(f"unknown format {fmt!r}")
    profile = format_profile(entry)
    if device is not None:
        from questions.rules import device_accepts_format
        if not device_accepts_format(device, entry):
            return {
                "format": entry["name"],
                "n": 0,
                "questions": [],
                "skipped_device": True,
                "device_class": device.get("class"),
                "source": catalog["source"],
                "label": catalog.get("label"),
                "verification": "UNVERIFIED",
                "accuracy_only": profile["accuracy_only"],
                "gemm": profile["gemm"],
            }

    rows = []
    skipped = 0
    for question in catalog["questions"]:
        if question.get("applies_to") == "review":
            skipped += 1
            continue
        mode = (question.get("applicability") or {}).get(entry["name"])
        note = (question.get("adaptation_notes") or {}).get(entry["name"])
        if not mode:
            # Recompute in case the catalog was loaded without this format.
            mode, note = question_applies(question, profile)
        if not mode:
            skipped += 1
            continue
        text = question["text"]
        if mode == "adapt" and note:
            asked = f"{text} [adapt {entry['name']}: {note}]"
        elif mode == "format-only":
            asked = f"{text} [format-only {entry['name']}]"
        else:
            asked = text
        rows.append({
            "id": question["id"],
            "family": question["family"],
            "tag": question["tag"],
            "text": asked,
            "source_text": question["text"],
            "mode": mode,
            "adaptation_note": note,
            "format": entry["name"],
            "verification": "UNVERIFIED",
            "status": "QUEUED",
        })
    return {
        "format": entry["name"],
        "kind": entry.get("kind"),
        "n": len(rows),
        "n_skipped": skipped,
        "questions": rows,
        "source": catalog["source"],
        "label": catalog.get("label"),
        "fixture": catalog.get("fixture"),
        "verification": "UNVERIFIED",
        "accuracy_only": profile["accuracy_only"],
        "gemm": profile["gemm"],
        "home": profile["home"],
        "domain": entry.get("domain"),
    }


def expand_all(*, catalog=None, registry=None, device=None, formats=None):
    catalog = catalog or load_catalog()
    registry = registry or dtype_registry.load_registry()
    names = list(formats) if formats else [e["name"] for e in registry["types"]]
    per_format = {}
    dtype_total = 0
    for name in names:
        expanded = expand_format(
            name, catalog=catalog, registry=registry, device=device)
        per_format[expanded["format"]] = expanded
        dtype_total += expanded["n"]
    from dtype_matrix.applicability import family_applies
    from dtype_matrix.families import MATRIX_FAMILIES
    by_name = {e["name"]: e for e in registry["types"]}
    crossed = 0
    for fmt, payload in per_format.items():
        entry = by_name.get(fmt)
        if entry is None:
            continue
        n_fam = sum(
            1 for fam in MATRIX_FAMILIES if family_applies(fam, entry)[0]
        )
        crossed += payload["n"] * n_fam
    return {
        "source": catalog["source"],
        "label": catalog.get("label"),
        "fixture": catalog.get("fixture"),
        "n_formats": len(per_format),
        "n_grid_families": len(MATRIX_FAMILIES),
        "n_instances_dtype": dtype_total,
        "n_instances": crossed,
        "n_review": catalog.get("n_review", 0),
        "review_ids": catalog.get("review_ids") or [],
        "instance_math": (
            "expandable ideas x applicable dtypes x applicable Phase 13 families"
        ),
        "per_format": {k: v["n"] for k, v in per_format.items()},
        "sets": per_format,
        "verification": "UNVERIFIED",
        "catalog_n": catalog["n"],
        "tag_counts": catalog["tag_counts"],
        "batch_pointer_rows": catalog["batch_pointer_rows"],
    }


def format_counts(expansion=None, **kwargs):
    expansion = expansion or expand_all(**kwargs)
    return dict(expansion["per_format"])


def write_expansion(expansion, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        "source": expansion["source"],
        "label": expansion.get("label"),
        "n_formats": expansion["n_formats"],
        "n_instances": expansion["n_instances"],
        "per_format": expansion["per_format"],
        "verification": "UNVERIFIED",
        "tag_counts": expansion.get("tag_counts"),
        "batch_pointer_rows": expansion.get("batch_pointer_rows"),
    }
    (out / "expansion-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sets = expansion.get("sets") or {}
    for name, payload in sets.items():
        slim = dict(payload)
        (out / f"{name}.json").write_text(
            json.dumps(slim, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def expansion_with_fp8_walls(*, root=None):
    expansion = expand_all()
    walls = resolve_fp8_blocked(root=root)
    expansion["fp8_blocked_resolution"] = {
        "n_blocked": walls["n_blocked"],
        "n_path": walls["n_path"],
        "n_wall": walls["n_wall"],
        "policy": walls["policy"],
    }
    return expansion
