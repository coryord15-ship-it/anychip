"""Feed Phase 9 sample stats and census into the report card."""
from __future__ import annotations

from unit_variation.census import EXPECTATIONS
from unit_variation.common import (
    STANDING_RULE,
    UNMEASURED_NOTE,
    is_fixture_blob,
    load_sample_set,
    sku_id_for_device,
)
from unit_variation.compare import compare_chip
from unit_variation.stats import summarize_samples

VARIATION_INTRO = (
    "Fed from Phase 9 sample records (`anychip samples`) and the "
    "read-only enabled-unit census (`anychip census`). Same-SKU spread "
    "covers clock, voltage, leakage proxy (power at the observed clock "
    "and voltage), and throughput. Rows with no live measurement are "
    "UNVERIFIED. Fixture records are never copied onto this card. "
    + STANDING_RULE
)

VARIATION_ROWS = (
    ("sample_count", "Sample count", "n"),
    ("clock_spread", "Clock spread (mean / stdev / min / max / p50)",
     "clock_mhz"),
    ("voltage_spread", "Voltage spread (mean / stdev / min / max / p50)",
     "voltage_mv"),
    ("leakage_spread",
     "Leakage proxy spread (power at observed clock/voltage)",
     "leakage_proxy_w"),
    ("throughput_spread", "Throughput spread", "throughput"),
    ("enabled_units", "Enabled units (CUs or cores)", "enabled"),
    ("enabled_wgps_ccds", "Enabled WGPs (GPU) or CCDs (CPU)", "wgp_ccd"),
    ("enabled_ses", "Enabled shader engines", "ses"),
    ("fused_off", "Fused-off units versus SKU claim", "fused"),
    ("owner_expectation", "Owner census expectation", "expectation"),
)


def _format_spread(summary, unit):
    if not summary or not summary.get("n"):
        return None
    parts = [
        f"n={summary['n']}",
        f"mean={summary['mean']}",
        f"stdev={summary['stdev']}",
        f"min={summary['min']}",
        f"max={summary['max']}",
        f"p50={summary['p50']}",
        f"p90={summary['p90']}",
        f"p99={summary['p99']}",
    ]
    text = " ".join(parts)
    if unit:
        text = f"{text} {unit}"
    return text


def _live_bundle(records, *, allow_fixture=False):
    if not records:
        return None
    if is_fixture_blob(records) and not allow_fixture:
        return None
    samples = []
    for sample in records.get("samples") or []:
        if is_fixture_blob(sample) and not allow_fixture:
            continue
        samples.append(sample)
    if not samples and not allow_fixture:
        return None
    census = records.get("census")
    if census and is_fixture_blob(census) and not allow_fixture:
        census = None
    return {"samples": samples, "census": census, "records": records}


def variation_section(spec, *, root=None, records=None, allow_fixture=False):
    spec = spec or {}
    sku_id = spec.get("sku_id") or sku_id_for_device(spec.get("arch"))
    if records is None:
        records = load_sample_set(sku_id, root=root)
    live = _live_bundle(records, allow_fixture=allow_fixture)
    stats = None
    census = None
    evidence = None
    if live:
        stats = summarize_samples(live["samples"], sku_id=sku_id)
        census = live.get("census")
        evidence = (records or {}).get("source_record") or (
            f"samples/records/{sku_id}.json")
    expectation = EXPECTATIONS.get(sku_id)
    rows = []
    for row_id, label, key in VARIATION_ROWS:
        measured = None
        note = UNMEASURED_NOTE
        unit = None
        if key == "n" and stats:
            measured = stats.get("n_samples")
            note = "Live same-SKU sample count."
        elif key in ("clock_mhz", "voltage_mv", "leakage_proxy_w",
                     "throughput") and stats:
            summary = (stats.get("metrics") or {}).get(key) or {}
            unit = {
                "clock_mhz": "MHz",
                "voltage_mv": "mV",
                "leakage_proxy_w": "W",
                "throughput": None,
            }.get(key)
            measured = _format_spread(summary, unit)
            if measured:
                note = (
                    "Spread uses mean, sample stdev (n-1), min/max, and "
                    "linear-interpolated p50/p90/p99."
                )
            elif summary.get("note"):
                note = summary.get("note")
        elif key == "enabled" and census:
            if census.get("kind") == "cpu":
                measured = census.get("enabled_cores")
                unit = "cores"
            else:
                measured = census.get("enabled_cus")
                unit = "CU"
            if measured is not None:
                note = (
                    f"Read-only census via {census.get('reader_used')}. "
                    "Total silicon units stay unread unless a reader "
                    "exposes them."
                )
            elif census.get("wall_reason"):
                note = census.get("wall_reason")
        elif key == "wgp_ccd" and census:
            if census.get("kind") == "cpu":
                measured = census.get("enabled_ccds")
                unit = "CCD"
            else:
                measured = census.get("enabled_wgps")
                unit = "WGP"
            if measured is not None:
                note = "Derived from the enabled-unit census."
        elif key == "ses" and census:
            if census.get("kind") == "cpu":
                measured = None
                note = "Shader engines are a GPU census field."
            else:
                measured = census.get("enabled_ses")
                unit = "SE"
                if measured is not None:
                    note = (
                        f"Read-only census via {census.get('reader_used')}."
                    )
        elif key == "fused" and census:
            fused = census.get("fused_off") or {}
            if fused.get("readable"):
                measured = fused.get("fused_off")
                unit = "units"
                note = fused.get("note") or ""
            else:
                note = fused.get("note") or UNMEASURED_NOTE
        elif key == "expectation":
            if expectation:
                measured = None
                note = expectation.get("note")
            else:
                note = (
                    "No owner census expectation is recorded for this SKU."
                )
        rows.append({
            "id": row_id,
            "label": label,
            "measured": measured,
            "unit": unit,
            "verdict": "UNVERIFIED",
            "evidence": evidence if measured is not None else None,
            "note": note,
        })
    return {
        "title": "Unit variation",
        "sku_id": sku_id,
        "live": bool(live),
        "intro": VARIATION_INTRO,
        "rows": rows,
        "stats": stats,
        "census": census,
        "expectation": expectation,
        "standing_rule": STANDING_RULE,
    }


ACROSS_INTRO = (
    "Across-units comparison from `anychip compare`. Every committed unit "
    "is kept. Spread, confidence intervals, and best-known configs stay "
    "UNVERIFIED or n=1 when only one unit exists. Best-known configs are "
    "labelled correlation, n=<units> until a controlled A/B exists. "
    "Correlation is not cause. Fixture records are never copied onto this "
    "card. Kernel TF/TOPS stay separate from tok/s."
)


def _chip_id_from_spec(spec):
    spec = spec or {}
    profile = str(spec.get("profile") or "")
    if "/chips/" in profile.replace("\\", "/") or profile.startswith("chips/"):
        parts = profile.replace("\\", "/").split("/")
        if len(parts) >= 3 and parts[0] == "chips":
            return parts[2]
    arch = spec.get("arch")
    if arch:
        return arch
    return spec.get("sku_id")


def across_units_section(spec, *, root=None):
    """Per-chip Across units report-card section. Real chips only."""
    chip_id = _chip_id_from_spec(spec)
    n_units = 0
    compare = None
    evidence = None
    note_n1 = (
        "Only one committed unit exists for this chip. Spread stays "
        "UNVERIFIED / n=1. A second anonymized unit is required."
    )
    try:
        compare = compare_chip(chip_id, root=root)
        n_units = int(compare.get("n_units") or 0)
        evidence = f"chips/*/{{chip_id}}/records/".replace("{chip_id}", str(chip_id))
        from chip_layout.paths import find_chip, repo_root
        from pathlib import Path
        root_path = Path(root) if root else repo_root()
        _v, cid, folder = find_chip(chip_id, root=root_path)
        evidence = str((folder / "records").relative_to(root_path))
        chip_id = cid
    except (KeyError, FileNotFoundError, OSError, ValueError):
        compare = None
        n_units = 0
    best = None
    if compare and compare.get("best_known"):
        # Prefer a substrate headline family when present.
        preferred = (
            "iu4_wmma", "iu8_wmma", "f16_wmma", "swmmac_2_4_sparse",
        )
        by_fam = {row.get("family"): row for row in compare["best_known"]}
        for name in preferred:
            if name in by_fam:
                best = by_fam[name]
                break
        if best is None:
            best = compare["best_known"][0]
    spread_txt = None
    if compare and n_units >= 2:
        # Headline group with the most units, kernel only.
        kernel_groups = [
            g for g in (compare.get("groups") or [])
            if g.get("kind") == "kernel"
        ]
        if kernel_groups:
            kernel_groups.sort(key=lambda g: g.get("n_units") or 0, reverse=True)
            top = kernel_groups[0]
            summary = top.get("spread") or {}
            spread_txt = (
                f"{top.get('family')} n={summary.get('n')} "
                f"mean={summary.get('mean')} stdev={summary.get('stdev')} "
                f"min={summary.get('min')} max={summary.get('max')}"
            )
    best_txt = None
    best_label = None
    if best:
        best_label = best.get("label")
        best_txt = (
            f"{best.get('family')} settings_id={best.get('settings_id')} "
            f"({best_label})"
        )
    rows = [
        {
            "id": "unit_count",
            "label": "Unit count",
            "measured": n_units if n_units else None,
            "unit": "units",
            "verdict": "UNVERIFIED" if n_units < 2 else "UNVERIFIED",
            "evidence": evidence if n_units else None,
            "note": (
                note_n1 if n_units == 1 else
                ("No committed units." if n_units == 0 else
                 f"{n_units} committed units; every unit is kept.")
            ),
        },
        {
            "id": "spread",
            "label": "Spread across units",
            "measured": spread_txt,
            "unit": None,
            "verdict": "UNVERIFIED",
            "evidence": evidence if spread_txt else None,
            "note": (
                note_n1 if n_units < 2 else
                "Clock-normalized spread from anychip compare. "
                "UNVERIFIED until a claimed cross-unit baseline exists."
            ),
        },
        {
            "id": "best_known",
            "label": "Best-known config",
            "measured": best_txt,
            "unit": None,
            "verdict": "UNVERIFIED",
            "evidence": evidence if best_txt else None,
            "note": (
                f"Label: {best_label}. Correlation is not cause."
                if best_label else
                "No best-known config yet."
            ),
        },
    ]
    if n_units == 1:
        rows[0]["measured"] = "n=1"
        rows[0]["unit"] = None
        rows[1]["measured"] = "n=1"
        rows[2]["note"] = (
            f"Label: {best_label or 'correlation, n=1'}. "
            "Correlation is not cause. n=1 stays honest."
        )
    return {
        "title": "Across units",
        "chip_id": chip_id,
        "n_units": n_units,
        "intro": ACROSS_INTRO,
        "rows": rows,
        "best_known": best,
        "compare_status": (compare or {}).get("status"),
        "fixture_copied": False,
    }
