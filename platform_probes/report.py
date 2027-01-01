"""Feed Phase 8 records into the report card Platform section and perf/W."""
from __future__ import annotations

from platform_probes.common import (
    CONNECTOR_NOTE,
    FAMILIES,
    PMLOG_NOTE,
    UNMEASURED_NOTE,
    is_fixture_blob,
    load_records,
    perf_per_watt,
    sku_id_for_device,
)

PLATFORM_INTRO = (
    "Fed from Phase 8 platform probe records (`anychip platform-probes`). "
    "Rows with no live measurement are UNVERIFIED. Fixture records are "
    "never copied onto this card. " + CONNECTOR_NOTE
)

PLATFORM_ROWS = (
    ("pcie_link", "PCIe link gen/width", "pcie_dma", "link"),
    ("pcie_h2d_pinned", "DMA H2D pinned", "pcie_dma", "h2d_pinned_gbs"),
    ("pcie_h2d_pageable", "DMA H2D pageable", "pcie_dma", "h2d_pageable_gbs"),
    ("pcie_d2h_pinned", "DMA D2H pinned", "pcie_dma", "d2h_pinned_gbs"),
    ("pcie_d2h_pageable", "DMA D2H pageable", "pcie_dma", "d2h_pageable_gbs"),
    ("pcie_h2d_latency", "DMA H2D pinned latency", "pcie_dma",
     "h2d_pinned_latency_us"),
    ("nvme_read", "NVMe read throughput", "nvme_usb4", "nvme"),
    ("usb4_read", "USB4 read throughput", "nvme_usb4", "usb4"),
    ("power_idle", "Idle power draw", "power_transients", "idle_w"),
    ("power_peak", "Peak sampled power", "power_transients", "peak_w"),
    ("power_ramp", "Power ramp", "power_transients", "ramp_w"),
    ("power_interval", "Power sensor update interval", "power_transients",
     "interval"),
    ("thermal_edge", "Edge temperature", "thermals", "edge_c"),
    ("thermal_junction", "Junction / hotspot temperature", "thermals",
     "junction_c"),
    ("thermal_memory", "Memory temperature", "thermals", "memory_c"),
    ("thermal_throttle", "Throttle onset / behavior", "thermals", "throttle"),
    ("recovery_clean", "Clean recovery after hang/reset", "error_recovery",
     "clean_recovery"),
    ("hang_repro", "hipMemcpy2DAsync hang repro present", "error_recovery",
     "hang_repro_present"),
)


def _family_map(records, *, allow_fixture=False):
    out = {}
    if not records:
        return out
    if is_fixture_blob(records) and not allow_fixture:
        return out
    families = records.get("families") or records
    for name in FAMILIES:
        rec = families.get(name) if isinstance(families, dict) else None
        if not rec:
            continue
        if is_fixture_blob(rec) and not allow_fixture:
            continue
        out[name] = rec
    return out


def _metric(rec, key):
    if not rec or rec.get("status") != "ok":
        return None
    metrics = rec.get("metrics") or {}
    if key == "link":
        links = metrics.get("links") or []
        amd = [row for row in links if str(row.get("vendor") or "").endswith("1002")]
        chosen = (amd or links or [None])[0]
        if not chosen:
            return None
        gt = chosen.get("current_gt_s")
        width = chosen.get("current_width")
        if gt is None or width is None:
            return None
        return f"{gt} GT/s x{width}"
    if key == "nvme":
        nvme = metrics.get("nvme") or {}
        if isinstance(nvme, dict):
            return nvme.get("read_bw_mbs")
        return None
    if key == "usb4":
        usb4 = metrics.get("usb4") or {}
        if isinstance(usb4, dict):
            return usb4.get("read_bw_mbs")
        return None
    if key == "interval":
        update = metrics.get("update") or {}
        if update.get("interval_s") is not None:
            return update.get("interval_s")
        if update.get("lower_bound_s") is not None:
            return f">={update.get('lower_bound_s')} s (not ms-scale)"
        return None
    if key == "throttle":
        throttle = metrics.get("throttle") or {}
        return throttle.get("behavior")
    if key == "clean_recovery":
        value = metrics.get("clean_recovery")
        if value is True:
            return "yes"
        if value is False:
            return "no"
        return None
    if key == "hang_repro_present":
        if metrics.get("hang_repro_present") is True:
            return "yes"
        if metrics.get("hang_repro_present") is False:
            return "no"
        return None
    return metrics.get(key)


def platform_section(spec, *, root=None, records=None, allow_fixture=False):
    spec = spec or {}
    sku_id = spec.get("sku_id") or sku_id_for_device(spec.get("arch"))
    if records is None:
        records = load_records(sku_id, root=root)
    live = _family_map(records, allow_fixture=allow_fixture)
    rows = []
    for row_id, label, family, key in PLATFORM_ROWS:
        rec = live.get(family)
        measured = _metric(rec, key) if rec else None
        note = UNMEASURED_NOTE
        evidence = None
        unit = None
        if key.endswith("_gbs"):
            unit = "GB/s"
        elif key.endswith("_us"):
            unit = "us"
        elif key.endswith("_w") or key in ("idle_w", "peak_w", "ramp_w"):
            unit = "W"
        elif key.endswith("_c"):
            unit = "C"
        elif key == "nvme" or key == "usb4":
            unit = "MB/s"
        elif key == "interval" and isinstance(measured, float):
            unit = "s"
        if rec and rec.get("status") == "wall" and measured is None:
            note = rec.get("wall_reason") or rec.get("note") or UNMEASURED_NOTE
            evidence = rec.get("evidence")
        elif rec and measured is not None:
            evidence = rec.get("evidence") or (records or {}).get("source_record")
            note = rec.get("note") or ""
        if family == "power_transients":
            note = ((note + " ") if note else "") + PMLOG_NOTE
        rows.append({
            "id": row_id,
            "label": label,
            "family": family,
            "measured": measured,
            "unit": unit,
            "verdict": "UNVERIFIED",
            "evidence": evidence,
            "note": note.strip(),
        })
    return {
        "title": "Platform",
        "sku_id": sku_id,
        "live": bool(live),
        "intro": PLATFORM_INTRO,
        "rows": rows,
        "pmlog_note": PMLOG_NOTE,
        "connector_note": CONNECTOR_NOTE,
    }


def attach_perf_per_watt(rows, *, power_by_format=None, board_power_w=None):
    """Add perf_per_watt to every compute row. UNVERIFIED unless both exist.

    board_power_w is accepted only when a per-format map is absent and a
    same-kind power reading was recorded for that row. A GEMV board-power
    sample is not applied to matrix-issue or library-GEMM rows.
    """
    power_by_format = power_by_format or {}
    for row in rows:
        if row.get("section") != "compute":
            continue
        measured = row.get("measured")
        fmt = row.get("id")
        power_w = None
        if fmt in power_by_format:
            power_w = power_by_format[fmt]
        elif isinstance(row.get("power_w"), (int, float)):
            power_w = row.get("power_w")
        value = None
        if measured is not None and power_w is not None:
            try:
                value = perf_per_watt(float(measured), float(power_w))
            except (TypeError, ValueError):
                value = None
        row["power_w"] = power_w
        row["perf_per_watt"] = value
        row["perf_per_watt_verdict"] = (
            "UNVERIFIED" if value is None else "measured")
    return rows


def power_map_from_records(records, *, allow_fixture=False):
    live = _family_map(records, allow_fixture=allow_fixture)
    rec = live.get("perf_per_watt") or {}
    out = {}
    for item in ((rec.get("metrics") or {}).get("formats") or []):
        fmt = item.get("format")
        if fmt and item.get("power_w") is not None:
            out[fmt] = item.get("power_w")
    return out
