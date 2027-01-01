"""Load every unit's records for a chip. Never drop a unit."""
from __future__ import annotations

import json
from pathlib import Path

from chip_layout.paths import find_chip, repo_root
from unit_variation.common import is_fixture_blob
from unit_variation.settings_parse import parse_settings_path

KERNEL_UNITS = ("TOPS", "TF", "TFLOPS", "GOPS", "GFLOPS", "TOPS/W")
WORKLOAD_UNITS = ("tok/s", "t/s", "FPS", "fps")


def _read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def throughput_kind(unit):
    text = str(unit or "").strip()
    if text in WORKLOAD_UNITS or text.lower() in ("tok/s", "t/s"):
        return "workload"
    if text.upper() in {u.upper() for u in KERNEL_UNITS} or text in KERNEL_UNITS:
        return "kernel"
    if text:
        return "other"
    return None


def _as_records(data):
    if isinstance(data, list):
        return [row for row in data if isinstance(row, dict)]
    if isinstance(data, dict) and isinstance(data.get("records"), list):
        return [row for row in data["records"] if isinstance(row, dict)]
    if isinstance(data, dict) and (data.get("id") or data.get("measured") is not None):
        return [data]
    return []


def _clock_from(record):
    for key in ("sclk_stamp", "sclk_mhz_median_stamped", "sclk_mhz", "clock_mhz"):
        value = record.get(key)
        if value in (None, ""):
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if number > 0:
            return number
    return None


def _profile_records(profile, *, unit_id, settings_id, chip_id):
    """Turn committed profile measured cells into compare rows.

    Values are copied from the profile. Missing clocks stay missing.
    """
    rows = []
    if not isinstance(profile, dict):
        return rows
    cells = profile.get("cells") or {}
    for name, cell in cells.items():
        if not isinstance(cell, dict):
            continue
        measured = cell.get("measured")
        if measured is None:
            continue
        try:
            number = float(measured)
        except (TypeError, ValueError):
            continue
        unit = cell.get("unit") or "TF"
        rows.append({
            "id": f"{chip_id}-cell-{name}",
            "chip_id": chip_id,
            "unit_id": unit_id,
            "settings_id": settings_id,
            "family": f"cell:{name}",
            "test": f"cell:{name}",
            "config": (cell.get("boundary") or {}).get("shape") or "grid",
            "measured": number,
            "unit": unit,
            "kind": throughput_kind(unit) or "kernel",
            "sclk_stamp": _clock_from(cell) or _clock_from(cell.get("boundary") or {}),
            "measurement_class": cell.get("measurement_class") or cell.get("status"),
            "counting_basis": cell.get("counting_basis"),
            "attribution": cell.get("attribution"),
            "source": "profile.cells",
            "legacy_profile": True,
        })
    substrate = profile.get("substrate") or {}
    for family, entry in substrate.items():
        if not isinstance(entry, dict):
            continue
        settlement = entry.get("settlement") or {}
        _collect_settlement(
            rows, settlement, family=family, unit_id=unit_id,
            settings_id=settings_id, chip_id=chip_id, entry=entry,
            prefix="settlement")
        measured_eff = entry.get("measured_eff_tops") or {}
        if isinstance(measured_eff, dict):
            for shape, shape_entry in measured_eff.items():
                if not isinstance(shape_entry, dict):
                    continue
                for cfg_name in (
                    "settlement_best", "settlement_ilp4",
                ):
                    cfg = shape_entry.get(cfg_name)
                    if isinstance(cfg, dict) and cfg.get("eff_tops") is not None:
                        unit = "TOPS"
                        rows.append({
                            "id": f"{chip_id}-{family}-{shape}-{cfg_name}",
                            "chip_id": chip_id,
                            "unit_id": unit_id,
                            "settings_id": settings_id,
                            "family": family,
                            "test": f"{family}:{shape}:{cfg_name}",
                            "config": cfg.get("config") or cfg_name,
                            "measured": float(cfg["eff_tops"]),
                            "unit": unit,
                            "kind": "kernel",
                            "sclk_stamp": _clock_from(cfg),
                            "measurement_class": cfg.get("measurement_class")
                            or entry.get("measurement_class"),
                            "counting_basis": entry.get("counting_basis")
                            or "tops_v1",
                            "source": f"profile.substrate.{family}.{shape}.{cfg_name}",
                            "legacy_profile": True,
                        })
                secondary = shape_entry.get("settlement_960w_1chain")
                if secondary is not None:
                    try:
                        number = float(secondary)
                    except (TypeError, ValueError):
                        number = None
                    if number is not None:
                        rows.append({
                            "id": f"{chip_id}-{family}-{shape}-960w1",
                            "chip_id": chip_id,
                            "unit_id": unit_id,
                            "settings_id": settings_id,
                            "family": family,
                            "test": f"{family}:{shape}:settlement_960w_1chain",
                            "config": "960 waves x 1 chain",
                            "measured": number,
                            "unit": "TOPS",
                            "kind": "kernel",
                            "sclk_stamp": _clock_from(shape_entry),
                            "measurement_class": entry.get("measurement_class"),
                            "counting_basis": entry.get("counting_basis")
                            or "tops_v1",
                            "source": f"profile.substrate.{family}.{shape}.settlement_960w_1chain",
                            "legacy_profile": True,
                        })
    return rows


def _collect_settlement(rows, settlement, *, family, unit_id, settings_id,
                        chip_id, entry, prefix="settlement"):
    if not isinstance(settlement, dict):
        return
    clock = _clock_from(settlement)
    pairs = (
        ("best_config_tops", "TOPS", settlement.get("best_config") or "best_config"),
        ("why_config_960w_1chain_tops", "TOPS", "960 waves x 1 chain"),
        ("f32_acc_tf", "TF", settlement.get("label") or "f32_acc"),
        ("f16_acc_tf", "TF", settlement.get("label") or "f16_acc"),
    )
    for key, unit, config in pairs:
        if settlement.get(key) is None:
            continue
        try:
            number = float(settlement[key])
        except (TypeError, ValueError):
            continue
        rows.append({
            "id": f"{chip_id}-{family}-{key}",
            "chip_id": chip_id,
            "unit_id": unit_id,
            "settings_id": settings_id,
            "family": family,
            "test": f"{family}:{prefix}:{key}",
            "config": config,
            "measured": number,
            "unit": unit,
            "kind": "kernel",
            "sclk_stamp": clock,
            "measurement_class": entry.get("measurement_class"),
            "counting_basis": entry.get("counting_basis") or "tops_v1",
            "source": f"profile.substrate.{family}.{prefix}.{key}",
            "legacy_profile": True,
        })
    fb1 = settlement.get("feedback_matched_fb1")
    if isinstance(fb1, dict):
        _collect_settlement(
            rows, fb1, family=family, unit_id=unit_id,
            settings_id=settings_id, chip_id=chip_id, entry=entry,
            prefix="settlement.feedback_matched_fb1")
        for row in rows:
            if "feedback_matched_fb1" in str(row.get("source")):
                if row.get("source", "").endswith("best_config_tops"):
                    row["config"] = fb1.get("best_config") or row.get("config")
    best = settlement.get("best_config")
    if isinstance(best, dict):
        nested_clock = _clock_from(best) or clock
        for key, unit in (("f32_acc_tf", "TF"), ("f16_acc_tf", "TF"),
                          ("best_config_tops", "TOPS")):
            if best.get(key) is None:
                continue
            try:
                number = float(best[key])
            except (TypeError, ValueError):
                continue
            rows.append({
                "id": f"{chip_id}-{family}-best-{key}",
                "chip_id": chip_id,
                "unit_id": unit_id,
                "settings_id": settings_id,
                "family": family,
                "test": f"{family}:{prefix}:best_config:{key}",
                "config": best.get("label") or "best_config",
                "measured": number,
                "unit": unit,
                "kind": "kernel",
                "sclk_stamp": nested_clock,
                "measurement_class": entry.get("measurement_class"),
                "counting_basis": entry.get("counting_basis") or "tops_v1",
                "source": f"profile.substrate.{family}.{prefix}.best_config.{key}",
                "legacy_profile": True,
            })


def _normalize_record(record, *, unit_id, settings_id, chip_id, source):
    row = dict(record)
    row.setdefault("unit_id", unit_id)
    row.setdefault("settings_id", settings_id)
    row.setdefault("chip_id", chip_id)
    row.setdefault("source", source)
    unit = row.get("unit")
    row["kind"] = row.get("kind") or throughput_kind(unit)
    if row.get("sclk_stamp") in (None, ""):
        clock = _clock_from(row)
        if clock is not None:
            row["sclk_stamp"] = clock
    family = row.get("family") or row.get("column") or row.get("id")
    row["family"] = family
    row["config"] = row.get("config") or "recorded"
    row.setdefault("test", family)
    return row


def load_chip_units(chip_id, *, root=None, allow_fixture=False):
    """Return every unit folder and its records. Units are never dropped."""
    root = Path(root) if root else repo_root()
    vendor, cid, folder = find_chip(chip_id, root=root)
    settings = parse_settings_path(folder / "SETTINGS-AND-SUGGESTIONS.md")
    profile = None
    profile_path = folder / "profile.json"
    if profile_path.is_file():
        profile = _read_json(profile_path)
    units = []
    records_dir = folder / "records"
    if records_dir.is_dir():
        for unit_path in sorted(p for p in records_dir.iterdir() if p.is_dir()):
            unit_meta = {}
            unit_json = unit_path / "unit.json"
            if unit_json.is_file():
                unit_meta = _read_json(unit_json)
            unit_id = unit_meta.get("unit_id") or unit_path.name
            settings_id = unit_meta.get("settings_id")
            records = []
            saw_numeric = False
            for rec_path in sorted(unit_path.rglob("*.json")):
                if rec_path.name == "unit.json":
                    continue
                data = _read_json(rec_path)
                if is_fixture_blob(data) and not allow_fixture:
                    continue
                rel = str(rec_path.relative_to(root))
                for record in _as_records(data):
                    if record.get("superseded_by"):
                        continue
                    row = _normalize_record(
                        record, unit_id=unit_id,
                        settings_id=record.get("settings_id") or settings_id,
                        chip_id=cid, source=rel)
                    records.append(row)
                    if row.get("measured") is not None:
                        saw_numeric = True
            if not saw_numeric and profile is not None:
                for row in _profile_records(
                        profile, unit_id=unit_id, settings_id=settings_id,
                        chip_id=cid):
                    records.append(row)
            units.append({
                "unit_id": unit_id,
                "unit_folder": unit_path.name,
                "settings_id": settings_id,
                "settings": (settings.get("by_id") or {}).get(settings_id) or {},
                "records": records,
                "n_records": len(records),
                "path": str(unit_path.relative_to(root)),
            })
    return {
        "vendor": vendor,
        "chip_id": cid,
        "path": str(folder.relative_to(root)),
        "n_units": len(units),
        "units": units,
        "settings": settings,
        "fixture": False,
    }


def load_fixture_bundle(path):
    data = _read_json(path)
    if not is_fixture_blob(data):
        raise ValueError("compare fixture must be labelled FIXTURE DATA")
    settings_by_id = {}
    for block in data.get("settings") or []:
        sid = block.get("id")
        if sid:
            settings_by_id[sid] = block
    units = []
    for unit in data.get("units") or []:
        unit_id = unit.get("unit_id")
        settings_id = unit.get("settings_id")
        records = []
        for record in unit.get("records") or []:
            row = _normalize_record(
                record, unit_id=unit_id,
                settings_id=record.get("settings_id") or settings_id,
                chip_id=data.get("chip_id"),
                source=str(path))
            row["fixture"] = True
            records.append(row)
        units.append({
            "unit_id": unit_id,
            "unit_folder": unit.get("unit_folder") or unit_id,
            "settings_id": settings_id,
            "settings": settings_by_id.get(settings_id) or unit.get("settings") or {},
            "records": records,
            "n_records": len(records),
            "path": str(path),
        })
    return {
        "vendor": data.get("vendor") or "fixture",
        "chip_id": data.get("chip_id"),
        "path": str(path),
        "n_units": len(units),
        "units": units,
        "settings": {"blocks": data.get("settings") or [], "by_id": settings_by_id},
        "fixture": True,
        "label": data.get("label") or "FIXTURE DATA - not a real measurement",
    }
