"""Same-SKU sample statistics: mean, stdev, min/max, percentiles."""
from __future__ import annotations

import math

from unit_variation.common import assert_not_blocked
from unit_variation.schema import sanitize_sample, validate_sample

PERCENTILE_METHOD = (
    "linear interpolation on sorted samples; rank = (p/100)*(n-1)"
)
STDEV_METHOD = "sample standard deviation, divisor n-1; null when n < 2"
METRIC_KEYS = (
    "clock_mhz",
    "voltage_mv",
    "leakage_proxy_w",
    "throughput",
)


def percentile(values, p):
    xs = sorted(float(v) for v in values)
    n = len(xs)
    if n == 0:
        return None
    if n == 1:
        return xs[0]
    if p <= 0:
        return xs[0]
    if p >= 100:
        return xs[-1]
    rank = (float(p) / 100.0) * (n - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return xs[lo]
    frac = rank - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


def summarize_values(values):
    xs = []
    for value in values:
        if value is None:
            continue
        try:
            xs.append(float(value))
        except (TypeError, ValueError):
            continue
    n = len(xs)
    empty = {
        "n": 0,
        "mean": None,
        "stdev": None,
        "min": None,
        "max": None,
        "p50": None,
        "p90": None,
        "p99": None,
        "percentile_method": PERCENTILE_METHOD,
        "stdev_method": STDEV_METHOD,
    }
    if n == 0:
        return empty
    mean = sum(xs) / n
    stdev = None
    if n >= 2:
        var = sum((x - mean) ** 2 for x in xs) / (n - 1)
        stdev = math.sqrt(var)
    return {
        "n": n,
        "mean": mean,
        "stdev": stdev,
        "min": min(xs),
        "max": max(xs),
        "p50": percentile(xs, 50),
        "p90": percentile(xs, 90),
        "p99": percentile(xs, 99),
        "percentile_method": PERCENTILE_METHOD,
        "stdev_method": STDEV_METHOD,
    }


CI_METHOD = (
    "normal approximation: mean +/- 1.96 * sample stdev / sqrt(n); "
    "null when n < 2"
)
OUTLIER_RELATIVE = 0.20
OUTLIER_METHOD = (
    "flag when |value - median| / |median| > 0.20; warn-only, never drop a unit"
)


def confidence_interval(summary, *, level=0.95):
    """Simple mean CI. Reuses summarize_values output. Null when n < 2."""
    summary = summary or {}
    n = int(summary.get("n") or 0)
    mean = summary.get("mean")
    stdev = summary.get("stdev")
    empty = {
        "n": n,
        "level": level,
        "low": None,
        "high": None,
        "method": CI_METHOD,
    }
    if n < 2 or mean is None or stdev is None:
        return empty
    half = 1.959963984540054 * float(stdev) / math.sqrt(n)
    return {
        "n": n,
        "level": level,
        "low": float(mean) - half,
        "high": float(mean) + half,
        "method": CI_METHOD,
    }


def outlier_flags(rows, *, value_key="value", id_key="unit_id",
                  threshold=OUTLIER_RELATIVE):
    """Flag outliers. Never drops a row. Needs n >= 2."""
    usable = []
    for row in rows or []:
        value = row.get(value_key) if isinstance(row, dict) else row
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        usable.append((row, number))
    flags = []
    if len(usable) < 2:
        return flags
    mid = percentile([n for _r, n in usable], 50)
    if not mid:
        return flags
    for row, number in usable:
        rel = abs(number - mid) / abs(mid)
        if rel > threshold:
            flags.append({
                "unit_id": row.get(id_key) if isinstance(row, dict) else None,
                "record_id": row.get("id") if isinstance(row, dict) else None,
                "value": number,
                "median": mid,
                "relative_delta": rel,
                "threshold": threshold,
                "method": OUTLIER_METHOD,
            })
    return flags


def _metric_value(sample, key):
    measurements = sample.get("measurements") or {}
    if key == "throughput":
        thr = measurements.get("throughput")
        if isinstance(thr, dict):
            return thr.get("value")
        return thr
    if key == "leakage_proxy_w":
        if measurements.get("leakage_proxy_w") is not None:
            return measurements.get("leakage_proxy_w")
        proxy = measurements.get("leakage_proxy") or {}
        if isinstance(proxy, dict):
            return proxy.get("power_w")
        return None
    return measurements.get(key)


def summarize_samples(samples, *, sku_id=None, include_community=False):
    """Summarize same-SKU samples. Unsigned community rows stay out by default."""
    cleaned = []
    skipped_community = 0
    skipped_sku = 0
    for raw in samples or []:
        sample = raw if not any(
            k in (raw or {}) for k in ("serial", "serial_number", "unique_id")
        ) else sanitize_sample(raw)
        problems = validate_sample(sample, allow_missing_hash=True)
        if problems:
            raise ValueError("sample invalid: " + "; ".join(problems))
        if sku_id and sample.get("sku_id") != sku_id:
            skipped_sku += 1
            continue
        origin = sample.get("origin") or "owner"
        community = sample.get("community") or {}
        unsigned = origin == "community" and not community.get("signature")
        if unsigned and not include_community:
            skipped_community += 1
            continue
        cleaned.append(sample)
    metrics = {}
    for key in METRIC_KEYS:
        metrics[key] = summarize_values(
            [_metric_value(sample, key) for sample in cleaned])
    throughput_units = []
    throughput_kinds = []
    for sample in cleaned:
        thr = (sample.get("measurements") or {}).get("throughput") or {}
        if isinstance(thr, dict):
            if thr.get("unit"):
                throughput_units.append(thr.get("unit"))
            if thr.get("kind"):
                throughput_kinds.append(thr.get("kind"))
    mixed_units = len(set(throughput_units)) > 1
    mixed_kinds = len(set(throughput_kinds)) > 1
    if mixed_units or mixed_kinds:
        metrics["throughput"] = summarize_values([])
        metrics["throughput"]["note"] = (
            "throughput units or kinds differ across samples; "
            "spread left uncomputed"
        )
    rec = {
        "schema": 1,
        "sku_id": sku_id,
        "n_samples": len(cleaned),
        "skipped_community_unsigned": skipped_community,
        "skipped_other_sku": skipped_sku,
        "include_community": bool(include_community),
        "sample_ids": [s.get("sample_id") for s in cleaned],
        "metrics": metrics,
        "percentile_method": PERCENTILE_METHOD,
        "stdev_method": STDEV_METHOD,
    }
    return assert_not_blocked(rec, "stats")
