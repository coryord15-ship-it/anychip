"""PCIe/DMA bandwidth and latency: host<->device, pinned vs pageable.

Link generation and width are read from sysfs (and lspci when present).
Theoretical link bandwidth is labelled theoretical. Measured DMA rates
come only from a live HIP copy or a labelled fixture.
"""
from __future__ import annotations

from platform_probes.common import (
    LIVE_COMMANDS,
    amd_gpu_pci_rows,
    boundary,
    list_pci_devices,
    ok_record,
    parse_gt_s,
    parse_link_width,
    parse_lspci_link,
    theoretical_pcie_gbs,
    utc_date,
    wall_record,
)

FAMILY = "pcie_dma"


def score_link(row):
    gt = parse_gt_s(row.get("current_link_speed"))
    width = parse_link_width(row.get("current_link_width"))
    max_gt = parse_gt_s(row.get("max_link_speed"))
    max_width = parse_link_width(row.get("max_link_width"))
    return {
        "bdf": row.get("bdf"),
        "vendor": row.get("vendor"),
        "device": row.get("device"),
        "current_gt_s": gt,
        "current_width": width,
        "max_gt_s": max_gt,
        "max_width": max_width,
        "theoretical_gbs": theoretical_pcie_gbs(gt, width),
        "theoretical_note": (
            "theoretical unidirectional payload ceiling from negotiated "
            "link; not a measured DMA rate"
        ),
    }


def score_fixture(payload, *, sku_id=None, device=None):
    payload = payload or {}
    fixture = bool(payload.get("fixture")) or (
        "FIXTURE DATA" in str(payload.get("label") or ""))
    pci_rows = payload.get("pci") or []
    links = [score_link(row) for row in pci_rows]
    dma = payload.get("dma") or {}
    lspci = parse_lspci_link(payload.get("lspci") or "")
    if payload.get("status") == "wall" or (not links and not dma):
        return wall_record(
            FAMILY,
            payload.get("wall_reason") or "no PCIe link or DMA samples",
            device=device or payload.get("device"),
            sku_id=sku_id or payload.get("sku_id"),
            fixture=fixture,
        )
    metrics = {
        "links": links,
        "lspci_links": lspci,
        "h2d_pinned_gbs": dma.get("h2d_pinned_gbs"),
        "h2d_pageable_gbs": dma.get("h2d_pageable_gbs"),
        "d2h_pinned_gbs": dma.get("d2h_pinned_gbs"),
        "d2h_pageable_gbs": dma.get("d2h_pageable_gbs"),
        "h2d_pinned_latency_us": dma.get("h2d_pinned_latency_us"),
        "h2d_pageable_latency_us": dma.get("h2d_pageable_latency_us"),
        "kind": "kernel_microbench" if dma else "sysfs_census",
    }
    b = payload.get("boundary") or boundary(
        device=device or payload.get("device"),
        driver=payload.get("driver"),
        rocm=payload.get("rocm"),
        clang=payload.get("clang"),
        shape=payload.get("shape") or "pcie-dma",
        date=payload.get("date") or utc_date(),
        source_record=payload.get("source_record"),
    )
    return ok_record(
        FAMILY, metrics,
        device=device or payload.get("device"),
        sku_id=sku_id or payload.get("sku_id"),
        fixture=fixture,
        kind=metrics["kind"],
        evidence=payload.get("evidence") or payload.get("source_record"),
        note=payload.get("note") or (
            "Link gen/width from sysfs or lspci. DMA rates are "
            "host<->device copies, pinned vs pageable. Theoretical "
            "PCIe bandwidth is not mixed with measured DMA."),
        boundary_fields=b,
        live_command=LIVE_COMMANDS[FAMILY],
    )


def census_host():
    devices = list_pci_devices()
    gpus = amd_gpu_pci_rows(devices)
    return {
        "pci": devices,
        "amd_gpus": [score_link(row) for row in gpus],
        "links": [score_link(row) for row in devices
                  if row.get("current_link_speed")],
    }


def live_command():
    return LIVE_COMMANDS[FAMILY]
