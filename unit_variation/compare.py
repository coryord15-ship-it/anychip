"""Clock-normalized cross-unit comparison. Extends Phase 9 stats.

Every unit stays in the report. Kernel TF/TOPS never mix with tok/s.
Settings-explained spread is correlation until a controlled A/B exists.
"""
from __future__ import annotations

from unit_variation.best_known import best_known_configs, find_controlled_ab
from unit_variation.common import FIXTURE_LABEL, assert_not_blocked
from unit_variation.records import load_chip_units, load_fixture_bundle
from unit_variation.settings_parse import (
    COMPARE_SETTING_KEYS,
    setting_is_unknown,
    settings_fingerprint,
)
from unit_variation.stats import (
    confidence_interval,
    outlier_flags,
    percentile,
    summarize_values,
)

KERNEL_VS_WORKLOAD = (
    "kernel TF/TOPS stay separate from tok/s; units are not mixed"
)
CORRELATION_NOTE = (
    "Settings-explained spread is correlation, not cause. A setting is "
    "labelled confirmed only after a controlled A/B: same unit, exactly "
    "one setting changed, both runs committed."
)


def clock_normalize(measured, sclk, ref_sclk):
    """Scale a measured rate to ref_sclk. Returns None if any input is missing."""
    if measured is None or sclk in (None, "") or ref_sclk in (None, ""):
        return None
    try:
        measured_f = float(measured)
        sclk_f = float(sclk)
        ref_f = float(ref_sclk)
    except (TypeError, ValueError):
        return None
    if sclk_f <= 0 or ref_f <= 0:
        return None
    return measured_f * (ref_f / sclk_f)


def _group_key(record):
    kind = record.get("kind") or "other"
    unit = record.get("unit") or ""
    family = record.get("family") or record.get("id") or "unknown"
    config = record.get("config") or "recorded"
    test = record.get("test") or family
    return (str(family), str(test), str(config), str(kind), str(unit))


def _numeric(record):
    value = record.get("measured")
    if value is None:
        value = record.get("value")
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _ref_clock(rows):
    clocks = []
    for row in rows:
        clock = row.get("sclk_stamp")
        try:
            number = float(clock)
        except (TypeError, ValueError):
            continue
        if number > 0:
            clocks.append(number)
    if not clocks:
        return None
    return percentile(clocks, 50)


def _variance(values):
    summary = summarize_values(values)
    stdev = summary.get("stdev")
    if stdev is None:
        return 0.0
    return float(stdev) ** 2


def _between_group_share(rows, field):
    groups = {}
    unknown = 0
    for row in rows:
        settings = row.get("settings") or {}
        value = settings.get(field)
        if setting_is_unknown(value):
            unknown += 1
            key = "unknown"
        else:
            key = str(value)
        groups.setdefault(key, []).append(row["compare_value"])
    distinct = [k for k in groups if k != "unknown"]
    if len(distinct) < 2:
        return {
            "field": field,
            "n_distinct": len(distinct),
            "n_unknown": unknown,
            "explained_share": 0.0,
            "groups": {
                key: summarize_values(vals) for key, vals in groups.items()
            },
            "note": (
                "setting does not vary across units with known values"
                if unknown == 0 else
                "setting is unknown on some units; share left at 0"
            ),
        }
    all_vals = [row["compare_value"] for row in rows]
    total = _variance(all_vals)
    grand = summarize_values(all_vals).get("mean") or 0.0
    between = 0.0
    n = len(all_vals)
    if n:
        for vals in groups.values():
            if not vals:
                continue
            mean = sum(vals) / len(vals)
            between += len(vals) * (mean - grand) ** 2
        between = between / n
    share = 0.0 if total <= 0 else max(0.0, min(1.0, between / total))
    return {
        "field": field,
        "n_distinct": len(distinct),
        "n_unknown": unknown,
        "explained_share": share,
        "between_variance": between,
        "total_variance": total,
        "groups": {
            key: summarize_values(vals) for key, vals in groups.items()
        },
        "note": "correlation only; not a cause",
    }


def _unexplained_share(rows):
    groups = {}
    for row in rows:
        key = settings_fingerprint(row.get("settings") or {})
        groups.setdefault(key, []).append(row["compare_value"])
    all_vals = [row["compare_value"] for row in rows]
    total = _variance(all_vals)
    if total <= 0:
        return {
            "unexplained_share": 0.0,
            "within_variance": 0.0,
            "total_variance": 0.0,
            "n_settings_groups": len(groups),
            "note": "no spread to decompose",
        }
    within_num = 0.0
    within_den = 0
    for vals in groups.values():
        if len(vals) < 2:
            continue
        within_num += _variance(vals) * (len(vals) - 1)
        within_den += len(vals) - 1
    within = (within_num / within_den) if within_den else 0.0
    # If every settings fingerprint is unique, residual silicon spread
    # cannot be isolated from settings; report unexplained as leftover
    # after the largest single-setting share is applied later.
    share = max(0.0, min(1.0, within / total)) if within_den else None
    return {
        "unexplained_share": share,
        "within_variance": within if within_den else None,
        "total_variance": total,
        "n_settings_groups": len(groups),
        "note": (
            "unit-to-unit spread among units that share the same settings "
            "fingerprint (silicon / unexplained)"
            if within_den else
            "every unit has a distinct or incomplete settings fingerprint; "
            "silicon residual cannot be isolated yet"
        ),
    }


def _compare_group(records, units_by_id):
    ref = _ref_clock(records)
    per_unit = []
    seen_units = set()
    for record in records:
        unit_id = record.get("unit_id")
        seen_units.add(unit_id)
        measured = _numeric(record)
        clock = record.get("sclk_stamp")
        normalized = clock_normalize(measured, clock, ref) if ref else None
        compare_value = normalized if normalized is not None else measured
        unit_meta = units_by_id.get(unit_id) or {}
        settings = unit_meta.get("settings") or record.get("settings") or {}
        per_unit.append({
            "unit_id": unit_id,
            "record_id": record.get("id"),
            "settings_id": record.get("settings_id") or unit_meta.get("settings_id"),
            "measured": measured,
            "unit": record.get("unit"),
            "kind": record.get("kind"),
            "sclk_stamp": clock,
            "clock_normalized": normalized,
            "clock_normalized_ok": normalized is not None,
            "compare_value": compare_value,
            "settings": settings,
            "counting_basis": record.get("counting_basis"),
            "attribution": record.get("attribution"),
            "measurement_class": record.get("measurement_class"),
            "source": record.get("source"),
        })
    # Keep units that have no row for this test/config.
    missing_units = [
        uid for uid in units_by_id if uid not in seen_units
    ]
    values = [row["compare_value"] for row in per_unit
              if row.get("compare_value") is not None]
    summary = summarize_values(values)
    ci = confidence_interval(summary)
    n_units = len({row["unit_id"] for row in per_unit})
    flags = outlier_flags(per_unit, value_key="compare_value") if n_units >= 2 else []
    decomposition = None
    status = "ok"
    if n_units < 2:
        status = "n=1" if n_units == 1 else "UNVERIFIED"
        decomposition = {
            "status": "UNVERIFIED",
            "n_units": n_units,
            "settings_explained": [],
            "unexplained": {
                "unexplained_share": None,
                "note": "spread across units needs n>=2; left UNVERIFIED",
            },
            "note": CORRELATION_NOTE,
        }
    else:
        settings_explained = [
            _between_group_share(per_unit, field)
            for field in COMPARE_SETTING_KEYS
        ]
        settings_explained.sort(
            key=lambda row: row.get("explained_share") or 0.0, reverse=True)
        unexplained = _unexplained_share(per_unit)
        if unexplained.get("unexplained_share") is None:
            top = settings_explained[0]["explained_share"] if settings_explained else 0.0
            unexplained["unexplained_share"] = max(0.0, 1.0 - top)
            unexplained["note"] = (
                (unexplained.get("note") or "")
                + "; leftover after the leading setting share is treated as "
                "unexplained until a same-settings pair exists"
            )
        decomposition = {
            "status": "correlation",
            "n_units": n_units,
            "settings_explained": settings_explained,
            "unexplained": unexplained,
            "leading_explanations": [
                row["field"] for row in settings_explained
                if (row.get("explained_share") or 0) > 0
            ],
            "note": CORRELATION_NOTE,
        }
    kinds = {row.get("kind") for row in per_unit}
    units_seen = {row.get("unit") for row in per_unit}
    mixed = len(kinds) > 1 or len(units_seen) > 1
    return {
        "family": records[0].get("family") if records else None,
        "test": (records[0].get("test") or records[0].get("family"))
        if records else None,
        "config": records[0].get("config") if records else None,
        "kind": records[0].get("kind") if records else None,
        "unit": records[0].get("unit") if records else None,
        "n_units": n_units,
        "n_records": len(per_unit),
        "ref_sclk": ref,
        "clock_normalized": bool(ref) and all(
            row.get("clock_normalized_ok") for row in per_unit),
        "units": per_unit,
        "units_missing_this_test": missing_units,
        "spread": summary,
        "confidence_interval": ci,
        "outliers": flags,
        "decomposition": decomposition,
        "status": status,
        "mixed_units_refused": mixed,
        "kernel_vs_workload": KERNEL_VS_WORKLOAD,
    }


def compare_bundle(bundle):
    units = list(bundle.get("units") or [])
    units_by_id = {u.get("unit_id"): u for u in units}
    grouped = {}
    dropped_superseded = 0
    for unit in units:
        for record in unit.get("records") or []:
            if record.get("superseded_by"):
                dropped_superseded += 1
                continue
            if _numeric(record) is None:
                continue
            key = _group_key(record)
            grouped.setdefault(key, []).append(record)
    groups = []
    mixed_refused = []
    for key, records in sorted(grouped.items()):
        kinds = {r.get("kind") for r in records}
        unit_names = {r.get("unit") for r in records}
        if ("kernel" in kinds and "workload" in kinds) or (
                any(str(u).lower() in ("tok/s", "t/s") for u in unit_names)
                and any(str(u).upper() in ("TOPS", "TF", "TFLOPS")
                        for u in unit_names)):
            mixed_refused.append({
                "family": key[0],
                "config": key[1],
                "reason": KERNEL_VS_WORKLOAD,
            })
            continue
        groups.append(_compare_group(records, units_by_id))
    n_units = bundle.get("n_units") or len(units)
    ab = find_controlled_ab(units)
    best = best_known_configs(units, ab_pairs=ab)
    report = {
        "schema": "anychip.compare.v1",
        "chip_id": bundle.get("chip_id"),
        "vendor": bundle.get("vendor"),
        "n_units": n_units,
        "unit_ids": [u.get("unit_id") for u in units],
        "units_kept": True,
        "averaged_away": False,
        "fixture": bool(bundle.get("fixture")),
        "label": bundle.get("label") if bundle.get("fixture") else None,
        "groups": groups,
        "n_groups": len(groups),
        "mixed_refused": mixed_refused,
        "best_known": best,
        "controlled_ab": ab,
        "kernel_vs_workload": KERNEL_VS_WORKLOAD,
        "correlation_note": CORRELATION_NOTE,
        "status": "n=1" if n_units == 1 else (
            "UNVERIFIED" if n_units < 1 else "ok"),
        "dropped_superseded": dropped_superseded,
    }
    if bundle.get("fixture"):
        report["label"] = bundle.get("label") or FIXTURE_LABEL
    return assert_not_blocked(report, "compare")


def compare_chip(chip_id, *, root=None, fixture=None):
    if fixture:
        bundle = load_fixture_bundle(fixture)
    else:
        bundle = load_chip_units(chip_id, root=root)
    return compare_bundle(bundle)


def format_compare(report):
    lines = [
        f"Compare {report.get('chip_id')}",
        f"units: {report.get('n_units')} (kept; never averaged away)",
        f"status: {report.get('status')}",
        KERNEL_VS_WORKLOAD,
        CORRELATION_NOTE,
        "",
    ]
    if report.get("fixture"):
        lines.append(report.get("label") or FIXTURE_LABEL)
        lines.append("")
    for group in report.get("groups") or []:
        spread = group.get("spread") or {}
        lines.append(
            f"- {group.get('family')} / {group.get('config')} "
            f"[{group.get('unit')}/{group.get('kind')}]: "
            f"n_units={group.get('n_units')} "
            f"mean={spread.get('mean')} stdev={spread.get('stdev')} "
            f"min={spread.get('min')} max={spread.get('max')} "
            f"status={group.get('status')}"
        )
        decomp = group.get("decomposition") or {}
        leading = decomp.get("leading_explanations") or []
        if leading:
            lines.append(
                "    settings-explained (correlation): " + ", ".join(leading))
        unexplained = (decomp.get("unexplained") or {}).get("unexplained_share")
        if unexplained is not None:
            lines.append(f"    unexplained silicon share: {unexplained}")
        if group.get("outliers"):
            lines.append(
                "    outliers: " + ", ".join(
                    str(o.get("unit_id")) for o in group["outliers"]))
    lines.append("")
    lines.append("best-known configs:")
    for row in report.get("best_known") or []:
        lines.append(
            f"- {row.get('family')}: {row.get('measured')} {row.get('unit')} "
            f"settings_id={row.get('settings_id')} label={row.get('label')}"
        )
    return "\n".join(lines) + "\n"
