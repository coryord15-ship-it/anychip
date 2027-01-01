"""Best-known config per chip family.

The settings behind the top result are labelled correlation, n=<units>
until a controlled A/B exists (same unit, exactly one setting changed,
both runs committed). Correlation is never presented as cause.
"""
from __future__ import annotations

from unit_variation.settings_parse import differing_setting_keys


def find_controlled_ab(units):
    """Return A/B pairs: same unit, exactly one setting field changed."""
    pairs = []
    for unit in units or []:
        records = [
            r for r in (unit.get("records") or [])
            if r.get("measured") is not None and not r.get("superseded_by")
        ]
        settings_by_id = {}
        if unit.get("settings") and unit.get("settings_id"):
            settings_by_id[unit.get("settings_id")] = unit.get("settings")
        for record in records:
            sid = record.get("settings_id")
            if sid and record.get("settings"):
                settings_by_id[sid] = record.get("settings")
        by_family = {}
        for record in records:
            family = record.get("family") or record.get("id")
            by_family.setdefault(family, []).append(record)
        for family, rows in by_family.items():
            for i, left in enumerate(rows):
                for right in rows[i + 1:]:
                    if left.get("unit_id") != right.get("unit_id") and (
                            left.get("unit_id") or unit.get("unit_id")) != (
                            right.get("unit_id") or unit.get("unit_id")):
                        continue
                    if (left.get("config") or "") != (right.get("config") or ""):
                        continue
                    if (left.get("unit") or "") != (right.get("unit") or ""):
                        continue
                    sid_a = left.get("settings_id")
                    sid_b = right.get("settings_id")
                    if not sid_a or not sid_b or sid_a == sid_b:
                        continue
                    block_a = (
                        left.get("settings")
                        or settings_by_id.get(sid_a)
                        or unit.get("settings")
                        or {}
                    )
                    block_b = (
                        right.get("settings")
                        or settings_by_id.get(sid_b)
                        or {}
                    )
                    # Prefer per-record settings snapshots when present.
                    changed = differing_setting_keys(block_a, block_b)
                    if len(changed) != 1:
                        continue
                    pairs.append({
                        "unit_id": unit.get("unit_id"),
                        "family": family,
                        "config": left.get("config"),
                        "setting": changed[0],
                        "settings_id_a": sid_a,
                        "settings_id_b": sid_b,
                        "record_id_a": left.get("id"),
                        "record_id_b": right.get("id"),
                        "measured_a": left.get("measured"),
                        "measured_b": right.get("measured"),
                        "label": "confirmed",
                        "note": (
                            "controlled A/B: same unit, exactly one setting "
                            "changed, both runs committed"
                        ),
                    })
    return pairs


def _top_record(records):
    clocks = []
    for record in records:
        clock = record.get("sclk_stamp")
        try:
            clock_f = float(clock) if clock not in (None, "") else None
        except (TypeError, ValueError):
            clock_f = None
        if clock_f and clock_f > 0:
            clocks.append(clock_f)
    ref = None
    if clocks:
        clocks_sorted = sorted(clocks)
        mid = len(clocks_sorted) // 2
        if len(clocks_sorted) % 2:
            ref = clocks_sorted[mid]
        else:
            ref = 0.5 * (clocks_sorted[mid - 1] + clocks_sorted[mid])
    best = None
    best_value = None
    for record in records:
        try:
            value = float(record.get("measured"))
        except (TypeError, ValueError):
            continue
        clock = record.get("sclk_stamp")
        try:
            clock_f = float(clock) if clock not in (None, "") else None
        except (TypeError, ValueError):
            clock_f = None
        # Rank by clock-normalized value when stamps exist; otherwise
        # rank by the committed measured value. Never invent a clock.
        if ref and clock_f and clock_f > 0:
            rank = value * (ref / clock_f)
        else:
            rank = value
        if best is None or rank > best_value:
            best = record
            best_value = rank
    return best


def best_known_configs(units, *, ab_pairs=None):
    n_units = len(units or [])
    by_family = {}
    for unit in units or []:
        for record in unit.get("records") or []:
            if record.get("measured") is None or record.get("superseded_by"):
                continue
            family = record.get("family") or record.get("id")
            by_family.setdefault(family, []).append({
                **record,
                "unit_id": record.get("unit_id") or unit.get("unit_id"),
                "settings_id": record.get("settings_id") or unit.get("settings_id"),
                "settings": record.get("settings") or unit.get("settings") or {},
            })
    confirmed_families = {
        (pair.get("family"), pair.get("setting"))
        for pair in (ab_pairs or [])
    }
    confirmed_family_names = {pair.get("family") for pair in (ab_pairs or [])}
    rows = []
    for family, records in sorted(by_family.items()):
        top = _top_record(records)
        if not top:
            continue
        label = f"correlation, n={n_units}"
        confirmed = family in confirmed_family_names
        if confirmed:
            label = "confirmed"
        rows.append({
            "family": family,
            "config": top.get("config"),
            "measured": top.get("measured"),
            "unit": top.get("unit"),
            "kind": top.get("kind"),
            "unit_id": top.get("unit_id"),
            "settings_id": top.get("settings_id"),
            "settings": top.get("settings") or {},
            "sclk_stamp": top.get("sclk_stamp"),
            "n_units": n_units,
            "n_records": len(records),
            "label": label,
            "confirmed": confirmed,
            "confirmed_settings": sorted({
                setting for fam, setting in confirmed_families if fam == family
            }),
            "note": (
                "controlled A/B on this family"
                if confirmed else
                "correlation only; not a cause. Label stays "
                f"'correlation, n={n_units}' until a controlled A/B exists"
            ),
        })
    return rows
