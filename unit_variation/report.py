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
