"""Current gfx1201 substrate figures from profiles/gfx1201.json.

Pre-settlement WHY-log figures (370.4, 186.1 as IU8 dense, 49.9,
192.8, 416.1) are historical. Current cards read settlement / FB1
records and clock-scale claimed peaks with each record's sclk stamp.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

PROFILE_REL = "profiles/gfx1201.json"
LEDGER_REL = "findings-ledger.json"
DEAD_PRESETTLEMENT = ("370.4", "186.1", "49.9", "192.8", "416.1")


def _read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def load_profile(root):
    return _read_json(Path(root) / PROFILE_REL)


def measurement_class(entry):
    text = (entry or {}).get("measurement_class") or ""
    if "rig-measured" in text:
        return "rig-measured"
    return None


def current_dense(entry):
    """Prefer FB1 best config, then settlement best, never a dead WHY figure."""
    entry = entry or {}
    settlement = entry.get("settlement") or {}
    fb1 = settlement.get("feedback_matched_fb1") or {}
    if fb1.get("best_config_tops") is not None:
        return {
            "measured": fb1["best_config_tops"],
            "sclk_mhz": fb1.get("sclk_mhz_median_stamped"),
            "pct_recorded": fb1.get("pct_of_clock_scaled_peak"),
            "clock_scaled_peak_recorded": fb1.get("clock_scaled_peak_tops"),
            "source_field": "settlement.feedback_matched_fb1.best_config_tops",
            "measurement_class": measurement_class(entry),
            "boundary": entry.get("boundary"),
        }
    if settlement.get("best_config_tops") is not None:
        return {
            "measured": settlement["best_config_tops"],
            "sclk_mhz": settlement.get("sclk_mhz_median_stamped"),
            "pct_recorded": settlement.get("pct_of_clock_scaled_peak"),
            "clock_scaled_peak_recorded": settlement.get("clock_scaled_peak_tops"),
            "source_field": "settlement.best_config_tops",
            "measurement_class": measurement_class(entry),
            "boundary": entry.get("boundary"),
        }
    return {
        "measured": None,
        "sclk_mhz": None,
        "source_field": None,
        "measurement_class": measurement_class(entry),
        "boundary": entry.get("boundary"),
    }


def current_sparse(swmmac, key):
    swmmac = swmmac or {}
    block = ((swmmac.get("measured_eff_tops") or {}).get(key) or {})
    value = block.get("settlement_960w_1chain")
    sclk = None
    clock = ((swmmac.get("boundary") or {}).get("clock") or "")
    match = re.search(r"sclk median\s+([0-9,]+)\s*MHz", clock)
    if match:
        sclk = int(match.group(1).replace(",", ""))
    return {
        "measured": value,
        "sclk_mhz": sclk,
        "source_field": f"measured_eff_tops.{key}.settlement_960w_1chain",
        "measurement_class": measurement_class(swmmac),
        "boundary": swmmac.get("boundary"),
        "why_unstamped": block.get("why_session_unstamped"),
    }


def clock_scaled_peak(claimed_peak, sclk_mhz, boost_mhz):
    if claimed_peak is None or sclk_mhz is None or not boost_mhz:
        return None
    return float(claimed_peak) * (float(sclk_mhz) / float(boost_mhz))


def pct_of_scaled_peak(measured, claimed_peak, sclk_mhz, boost_mhz):
    scaled = clock_scaled_peak(claimed_peak, sclk_mhz, boost_mhz)
    if measured is None or not scaled:
        return None, scaled
    return (100.0 * float(measured) / float(scaled)), scaled


def rig_verdict(measured, claimed_peak, sclk_mhz, boost_mhz):
    pct, scaled = pct_of_scaled_peak(
        measured, claimed_peak, sclk_mhz, boost_mhz)
    if pct is None:
        return "UNVERIFIED", None, scaled
    return f"{pct:.1f}% of clock-scaled peak", pct, scaled


def fp16_tt_finding(root):
    ledger = _read_json(Path(root) / LEDGER_REL)
    entry = None
    for item in ledger.get("entries") or []:
        if item.get("id") == "F-18669-fp16tt2048":
            entry = item
            break
    if not entry:
        return None
    title = entry.get("title") or ""
    tt = nn = None
    match = re.search(
        r"TT\s+(\d+\.\d+)\s+TF\s+vs\s+NN\s+(\d+\.\d+)\s+TF", title)
    if match:
        tt = float(match.group(1))
        nn = float(match.group(2))
    return {
        "id": entry.get("id"),
        "title": title,
        "status": entry.get("status"),
        "tt_tf": tt,
        "nn_tf": nn,
        "entry": entry,
    }
