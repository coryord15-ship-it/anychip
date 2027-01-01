"""Power transients, idle draw, and ramp. Sensor interval recorded honestly.

Never claims millisecond-scale sampling unless the observed sensor
update interval is itself millisecond-scale. Records whichever hwmon
power nodes exist (power1_average / power1_input). Windows PMLog power
on the 9070 XT was not exposed; Linux may differ.
"""
from __future__ import annotations

from platform_probes.common import (
    CONNECTOR_NOTE,
    LIVE_COMMANDS,
    PMLOG_NOTE,
    boundary,
    hwmon_nodes,
    measure_update_interval,
    ok_record,
    read_text,
    utc_date,
    wall_record,
)

FAMILY = "power_transients"


def pick_power_sensor(nodes=None, *, attribution=None, inventory=None):
    nodes = nodes if nodes is not None else hwmon_nodes()
    target_hwmon = None
    if attribution is not None or inventory is not None:
        from trust.attribution import (
            MISMATCH,
            build_inventory,
            hwmon_name,
            stamp_allowed,
        )
        inventory = inventory or build_inventory()
        devices = inventory.get("devices") or []
        if attribution:
            ok, verdict = stamp_allowed(attribution, inventory)
            if not ok:
                return {
                    "status": "wall",
                    "reason": MISMATCH,
                    "detail": verdict,
                }
            target_hwmon = (verdict.get("device") or {}).get("hwmon")
        elif len(devices) > 1:
            return {
                "status": "wall",
                "reason": MISMATCH,
                "detail": "multiple devices, no attribution claim",
            }
        elif len(devices) == 1:
            target_hwmon = devices[0].get("hwmon")
    preferred = []
    other = []
    for node in nodes:
        node_hwmon = None
        path = node.get("path") or ""
        if path:
            node_hwmon = path.rstrip("/").split("/")[-1]
        if target_hwmon and node_hwmon and node_hwmon != target_hwmon:
            continue
        bucket = preferred if node.get("name") == "amdgpu" else other
        for power in node.get("powers") or []:
            bucket.append({**power, "hwmon": node.get("name"),
                           "hwmon_path": node.get("path")})
    for item in preferred + other:
        if item.get("file") == "power1_average" and item.get("watts") is not None:
            return item
    for item in preferred + other:
        if item.get("watts") is not None:
            return item
    return None


def score_samples(samples, update):
    values = [float(v) for v in (samples or []) if v is not None]
    idle = values[0] if values else None
    peak = max(values) if values else None
    ramp = None
    if len(values) >= 2:
        ramp = values[-1] - values[0]
    ms_scale = bool((update or {}).get("ms_scale"))
    return {
        "n": len(values),
        "idle_w": idle,
        "peak_w": peak,
        "ramp_w": ramp,
        "samples_w": values,
        "update": update,
        "ms_scale_claimed": ms_scale,
        "sampling_note": (
            "ms-scale claimed" if ms_scale else
            "ms-scale not claimed; sensor update interval is slower "
            "or was not observed to change"
        ),
    }


def score_fixture(payload, *, sku_id=None, device=None):
    payload = payload or {}
    fixture = bool(payload.get("fixture")) or (
        "FIXTURE DATA" in str(payload.get("label") or ""))
    samples = payload.get("samples_w") or []
    update = payload.get("update") or {}
    if payload.get("status") == "wall" or not samples:
        return wall_record(
            FAMILY,
            payload.get("wall_reason") or "no power samples",
            device=device or payload.get("device"),
            sku_id=sku_id or payload.get("sku_id"),
            fixture=fixture,
            extra={"pmlog_note": PMLOG_NOTE, "connector_note": CONNECTOR_NOTE},
        )
    scored = score_samples(samples, update)
    metrics = {
        **scored,
        "sensor": payload.get("sensor"),
        "pmlog_note": PMLOG_NOTE,
        "connector_note": CONNECTOR_NOTE,
        "windows_pmlog_9070_power": payload.get(
            "windows_pmlog_9070_power", "not_exposed_on_owner_windows_driver"),
    }
    b = payload.get("boundary") or boundary(
        device=device or payload.get("device"),
        driver=payload.get("driver"),
        rocm=payload.get("rocm"),
        clang=payload.get("clang"),
        shape=payload.get("shape") or "power-transient",
        date=payload.get("date") or utc_date(),
        source_record=payload.get("source_record"),
    )
    return ok_record(
        FAMILY, metrics,
        device=device or payload.get("device"),
        sku_id=sku_id or payload.get("sku_id"),
        fixture=fixture,
        kind="power_sample",
        evidence=payload.get("evidence") or payload.get("source_record"),
        note=payload.get("note") or (
            f"{scored['sampling_note']}. {CONNECTOR_NOTE} {PMLOG_NOTE}"),
        boundary_fields=b,
        live_command=LIVE_COMMANDS[FAMILY],
    )


def read_sensor_watts(sensor):
    if not sensor or not sensor.get("path"):
        return None
    raw = (read_text(sensor["path"]) or "").strip()
    try:
        return int(raw) / 1e6
    except ValueError:
        return None


def live_sample(*, timeout_s=1.0, attribution=None, inventory=None):
    sensor = pick_power_sensor(attribution=attribution, inventory=inventory)
    if isinstance(sensor, dict) and sensor.get("reason") == "attribution mismatch":
        return None, {
            "changed": False,
            "interval_s": None,
            "ms_scale": False,
            "note": "attribution mismatch",
            "wall": sensor,
        }
    if sensor is None:
        return None, {
            "changed": False,
            "interval_s": None,
            "ms_scale": False,
            "note": "no hwmon power1_average or power1_input node readable",
        }
    update = measure_update_interval(
        lambda: read_sensor_watts(sensor), timeout_s=timeout_s)
    watts = read_sensor_watts(sensor)
    samples = [] if watts is None else [watts]
    return {"sensor": sensor, "samples_w": samples, "update": update}, update


def live_command():
    return LIVE_COMMANDS[FAMILY]
