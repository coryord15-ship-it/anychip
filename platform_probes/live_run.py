"""Live / smoke runner for Phase 8 platform probes.

On a machine without the GPU, fio, or hwmon nodes, each family writes
a wall or a host census. Numbers are never invented. Destructive hang
tests require allow_destructive=True.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from platform_probes.common import (
    DESTRUCTIVE_WARNING,
    FAMILIES,
    HANG_REPRO_NOTE,
    LIVE_COMMANDS,
    PMLOG_NOTE,
    boundary,
    find_hang_repro,
    parse_fio_json,
    parse_kv_lines,
    run_cmd,
    sku_id_for_device,
    utc_date,
    wall_record,
    which,
    write_json,
)
from platform_probes import error_recovery
from platform_probes import nvme_usb4
from platform_probes import pcie_dma
from platform_probes import perf_per_watt
from platform_probes import power_transients
from platform_probes import thermals

SCORERS = {
    "pcie_dma": pcie_dma.score_fixture,
    "nvme_usb4": nvme_usb4.score_fixture,
    "power_transients": power_transients.score_fixture,
    "thermals": thermals.score_fixture,
    "error_recovery": error_recovery.score_fixture,
    "perf_per_watt": perf_per_watt.score_fixture,
}

HERE = Path(__file__).resolve().parent
LIVE_DIR = HERE / "live"


def _float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _boundary(device, shape):
    return boundary(
        device=device, date=utc_date(), shape=shape, source_record=None)


def live_pcie_dma(device, sku_id, *, smoke=False):
    census = pcie_dma.census_host()
    lspci_text = ""
    tool = which("lspci")
    if tool:
        rc, out, err = run_cmd([tool, "-vv"], timeout=30)
        lspci_text = out or err
    payload = {
        "pci": census["pci"],
        "lspci": lspci_text,
        "device": device,
        "sku_id": sku_id,
        "date": utc_date(),
        "shape": "pcie-census",
    }
    hipcc = which("hipcc")
    src = LIVE_DIR / "pcie_dma.hip"
    if smoke or not hipcc:
        rec = pcie_dma.score_fixture(payload, sku_id=sku_id, device=device)
        if rec["status"] == "ok":
            rec["note"] = (
                (rec.get("note") or "") +
                " Host census only; DMA copy rates need hipcc and a GPU."
            ).strip()
            rec["metrics"]["dma_wall"] = (
                "hipcc not used in smoke" if smoke else "hipcc not found")
        elif not census["links"] and not census["amd_gpus"]:
            return wall_record(
                "pcie_dma",
                "no PCIe link speed/width in sysfs and hipcc/GPU DMA not run",
                device=device, sku_id=sku_id)
        return rec
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "pcie_dma"
        rc, out, err = run_cmd(
            [hipcc, str(src), "-o", str(binary)], timeout=120)
        if rc != 0:
            payload["wall_reason"] = f"hipcc failed: {(err or out)[:240]}"
            rec = pcie_dma.score_fixture(payload, sku_id=sku_id, device=device)
            rec["metrics"]["dma_wall"] = payload["wall_reason"]
            return rec
        rc, out, err = run_cmd([str(binary)], timeout=60)
        kv = parse_kv_lines(out)
        payload["dma"] = {
            "h2d_pinned_gbs": _float(kv.get("h2d_pinned_gbs")),
            "h2d_pageable_gbs": _float(kv.get("h2d_pageable_gbs")),
            "d2h_pinned_gbs": _float(kv.get("d2h_pinned_gbs")),
            "d2h_pageable_gbs": _float(kv.get("d2h_pageable_gbs")),
            "h2d_pinned_latency_us": _float(kv.get("h2d_pinned_latency_us")),
            "h2d_pageable_latency_us": _float(kv.get("h2d_pageable_latency_us")),
        }
        if rc != 0:
            payload["note"] = f"DMA binary rc={rc}: {(err or out)[:240]}"
    return pcie_dma.score_fixture(payload, sku_id=sku_id, device=device)


def _fio_readonly_tempfile():
    fio = which("fio")
    if not fio:
        return None, "fio not found"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "anychip-fio.bin"
        path.write_bytes(b"\0" * (8 * 1024 * 1024))
        argv = [
            fio, "--name=anychip-read", f"--filename={path}",
            "--readonly", "--rw=read", "--bs=1M", "--size=8M",
            "--direct=1", "--ioengine=psync", "--output-format=json",
        ]
        nvme_usb4.refuse_unsafe_fio(argv)
        rc, out, err = run_cmd(argv, timeout=60)
        if rc != 0:
            return None, f"fio rc={rc}: {(err or out)[:240]}"
        try:
            parsed = parse_fio_json(out)
        except Exception as exc:
            return None, f"fio JSON parse failed: {exc}"
        return parsed, None


def live_nvme_usb4(device, sku_id, *, smoke=False):
    census = nvme_usb4.census_host()
    parsed, fio_wall = _fio_readonly_tempfile()
    nvme_blocks = [b for b in census["blocks"] if b.get("nvme")]
    usb4_devs = census["usb4_devices"]
    payload = {
        "blocks": census["blocks"],
        "usb4_devices": usb4_devs,
        "device": device,
        "sku_id": sku_id,
        "date": utc_date(),
        "shape": "fio-readonly-tempfile",
        "fio_mode": "readonly-tempfile",
        "nvme": parsed if nvme_blocks or parsed else None,
        "usb4": None,
    }
    if parsed is None and not nvme_blocks and not usb4_devs:
        reason = fio_wall or "no NVMe block device, no USB4 device, fio unavailable"
        if smoke:
            # Smoke still scores the host census so the harness is CPU-testable.
            payload["nvme"] = {"census_only": True, "fio_wall": fio_wall}
            rec = nvme_usb4.score_fixture(payload, sku_id=sku_id, device=device)
            rec["note"] = (
                "Smoke census of block/USB4 devices. " + (fio_wall or "")
            ).strip()
            rec["metrics"]["usb4_wall"] = (
                "no USB4/Thunderbolt device on this host"
                if not usb4_devs else None)
            rec["metrics"]["nvme_wall"] = (
                "no nvme* block device on this host"
                if not nvme_blocks else None)
            return rec
        return wall_record("nvme_usb4", reason, device=device, sku_id=sku_id)
    rec = nvme_usb4.score_fixture(payload, sku_id=sku_id, device=device)
    if not usb4_devs:
        rec.setdefault("metrics", {})["usb4_wall"] = (
            "no USB4/Thunderbolt device present")
    if not nvme_blocks:
        rec.setdefault("metrics", {})["nvme_wall"] = (
            "no nvme* block device present; fio used a temp file on the "
            "host filesystem")
    if fio_wall:
        rec.setdefault("metrics", {})["fio_wall"] = fio_wall
    return rec


def live_power(device, sku_id, *, smoke=False):
    sampled, update = power_transients.live_sample(timeout_s=0.2 if smoke else 1.0)
    if sampled is None:
        rec = wall_record(
            "power_transients",
            (update or {}).get("note") or "no hwmon power sensor",
            device=device, sku_id=sku_id)
        rec["pmlog_note"] = PMLOG_NOTE
        rec["windows_pmlog_9070_power"] = "not_exposed_on_owner_windows_driver"
        rec["linux_hwmon"] = "no power1_average/input node on this host"
        return rec
    payload = {
        "samples_w": sampled["samples_w"],
        "update": sampled["update"],
        "sensor": sampled["sensor"],
        "device": device,
        "sku_id": sku_id,
        "date": utc_date(),
        "linux_hwmon": sampled["sensor"].get("file"),
    }
    rec = power_transients.score_fixture(payload, sku_id=sku_id, device=device)
    rec["metrics"]["linux_hwmon"] = sampled["sensor"]
    rec["metrics"]["windows_pmlog_9070_power"] = (
        "not_exposed_on_owner_windows_driver")
    return rec


def live_thermals(device, sku_id, *, smoke=False):
    classified = thermals.classify_temps()
    clocks = thermals.read_drm_clocks()
    if not classified.get("labelled"):
        return wall_record(
            "thermals",
            "no hwmon temp*_input nodes readable on this host",
            device=device, sku_id=sku_id)
    payload = {
        "temps": classified,
        "clocks": clocks,
        "samples": [],
        "device": device,
        "sku_id": sku_id,
        "date": utc_date(),
        "shape": "hwmon-temps",
    }
    return thermals.score_fixture(payload, sku_id=sku_id, device=device)


def live_error_recovery(device, sku_id, *, smoke=False, allow_destructive=False):
    hits = find_hang_repro()
    ras = error_recovery.ras_census()
    payload = {
        "ras": ras,
        "hang_repro_hits": hits,
        "destructive_allowed": bool(allow_destructive),
        "device": device,
        "sku_id": sku_id,
        "date": utc_date(),
        "shape": "recovery-census",
        "hang_observed": None,
        "reset_observed": None,
        "memory_error_observed": None,
        "recovered": None,
    }
    if allow_destructive:
        payload["note"] = DESTRUCTIVE_WARNING
        if not hits:
            payload["status"] = "ok"
            rec = error_recovery.score_fixture(
                payload, sku_id=sku_id, device=device)
            rec["metrics"]["destructive_wall"] = (
                " --allow-destructive was set, but no hipMemcpy2DAsync hang "
                "repro is present in this tree. " + HANG_REPRO_NOTE)
            rec["warning"] = DESTRUCTIVE_WARNING
            return rec
        payload["note"] = (
            DESTRUCTIVE_WARNING + " Hang repro files: " + ", ".join(hits))
    rec = error_recovery.score_fixture(payload, sku_id=sku_id, device=device)
    rec["warning"] = DESTRUCTIVE_WARNING if allow_destructive else None
    rec["metrics"]["hang_repro_note"] = HANG_REPRO_NOTE
    if not ras:
        rec["metrics"]["ras_wall"] = "no DRM card RAS/reset sysfs on this host"
    return rec


def live_perf_per_watt(device, sku_id, *, smoke=False, power_w=None):
    # Without a live per-format power+throughput pair, every format stays
    # UNVERIFIED. Existing compute-row throughputs are not paired with a
    # different-kind power reading.
    payload = {
        "formats": [],
        "device": device,
        "sku_id": sku_id,
        "date": utc_date(),
        "linux_hwmon": None,
        "windows_pmlog_9070_power": "not_exposed_on_owner_windows_driver",
        "status": "wall",
        "wall_reason": (
            "no same-session per-format throughput and power pair; "
            "perf/W stays UNVERIFIED. " + PMLOG_NOTE
        ),
    }
    sampled, _update = power_transients.live_sample(timeout_s=0.2 if smoke else 0.5)
    if sampled and sampled.get("samples_w"):
        payload["linux_hwmon"] = sampled["sensor"]
        payload["observed_power_w"] = sampled["samples_w"][0]
        payload["wall_reason"] = (
            "hwmon power was readable, but no same-session per-format "
            "throughput was recorded with it; perf/W stays UNVERIFIED."
        )
    return perf_per_watt.score_fixture(payload, sku_id=sku_id, device=device)


LIVE_FUNCS = {
    "pcie_dma": live_pcie_dma,
    "nvme_usb4": live_nvme_usb4,
    "power_transients": live_power,
    "thermals": live_thermals,
    "error_recovery": live_error_recovery,
    "perf_per_watt": live_perf_per_watt,
}


def run_live(family, *, device="gfx1201", out_dir=None, smoke=False,
             allow_destructive=False):
    sku_id = sku_id_for_device(device)
    names = list(FAMILIES) if family == "all" else [family]
    families = {}
    for name in names:
        fn = LIVE_FUNCS[name]
        if name == "error_recovery":
            rec = fn(device, sku_id, smoke=smoke,
                     allow_destructive=allow_destructive)
        elif name in ("pcie_dma", "nvme_usb4", "power_transients",
                      "thermals", "perf_per_watt"):
            rec = fn(device, sku_id, smoke=smoke)
        else:
            rec = fn(device, sku_id)
        families[name] = rec
    bundle = {
        "schema": 1,
        "sku_id": sku_id,
        "device": device,
        "smoke": bool(smoke),
        "fixture": False,
        "families": families,
        "live_commands": {k: LIVE_COMMANDS[k] for k in names},
        "destructive_default": "off",
    }
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"platform-{sku_id}.json"
        write_json(path, bundle)
        bundle["written"] = str(path)
    return bundle


def run_smoke(**kwargs):
    kwargs["smoke"] = True
    kwargs.setdefault("family", "all")
    return run_live(**kwargs)
