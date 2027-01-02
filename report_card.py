#!/usr/bin/env python3
"""Silicon report card: claimed specs vs measured evidence, per chip.

Usage:
  report_card.py gfx1201
  report_card.py gfx1010 --format both --out reports
  report_card.py 9900x3d --fixtures tests/fixtures/adapters/owner-roster.json

Every measured cell cites an in-repo evidence record. Missing claimed
or measured data grades UNVERIFIED. BLOCKED is not a report-card status.
Kernel microbenchmarks and real-workload tok/s never share a row.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from adapters import detect_all
import exposure_gaps
import gpu_probes
import platform_probes
import regress
import substrate_records
import unit_variation
import questions.report as questions_report
import dtype_matrix.report as dtype_matrix_report
import ai_boxes.report as ai_boxes_report
from trust.bundle import imported_section
from trust.private import is_private, redact_obj

VERDICTS = ("MATCH", "BEATS", "MISSES", "UNVERIFIED")


def verdict_allowed(verdict):
    if verdict in VERDICTS:
        return True
    return isinstance(verdict, str) and verdict.endswith(
        "% of clock-scaled peak")
REL_TOLERANCE = 0.05
SECTIONS = (
    "compute",
    "memory",
    "clocks",
    "power",
    "graphics_media",
    "exposure_gaps",
)
SECTION_TITLES = {
    "compute": "Compute per format",
    "memory": "Memory hierarchy",
    "clocks": "Clocks / boost",
    "power": "Power / efficiency",
    "graphics_media": "Graphics / media",
    "exposure_gaps": "Exposure gaps",
}

ROOT_CANDIDATES = (
    Path(__file__).resolve().parent,
    Path.cwd(),
)


def repo_root():
    env = os.environ.get("ANYCHIP_ROOT")
    if env:
        return Path(env)
    for cand in ROOT_CANDIDATES:
        if (cand / "specs" / "index.json").is_file():
            return cand
    return Path(__file__).resolve().parent


def _read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _read_text(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def load_index(root=None):
    root = Path(root) if root else repo_root()
    return _read_json(root / "specs" / "index.json")


def resolve_sku(device, root=None):
    root = Path(root) if root else repo_root()
    index = load_index(root)
    needle = str(device).strip()
    lowered = needle.lower()
    for sku_id, meta in index["skus"].items():
        ids = [sku_id] + list(meta.get("ids") or [])
        if needle in ids or lowered in {i.lower() for i in ids}:
            spec = _read_json(root / "specs" / meta["file"])
            spec["_file"] = f"specs/{meta['file']}"
            return spec
    raise KeyError(f"unknown device {device!r}")


def validate_spec(spec):
    """Every non-null claimed value must carry a URL and a claims string."""
    problems = []
    for name, field in (spec.get("fields") or {}).items():
        value = field.get("value")
        sources = field.get("sources") or []
        if value is None:
            if not field.get("note"):
                problems.append(f"{name}: null field missing note")
            continue
        if not sources:
            problems.append(f"{name}: claimed value has no source")
            continue
        for src in sources:
            if not src.get("url") or not src.get("claims"):
                problems.append(f"{name}: source missing url or claims")
    return problems


def grade(claimed, measured, *, compare="relative", hold=False):
    """Return MATCH / BEATS / MISSES / UNVERIFIED. Never BLOCKED."""
    if hold:
        return "UNVERIFIED"
    if claimed is None or measured is None:
        return "UNVERIFIED"
    if compare == "exact":
        if measured == claimed:
            return "MATCH"
        try:
            if float(measured) > float(claimed):
                return "BEATS"
        except (TypeError, ValueError):
            pass
        return "MISSES"
    if compare == "presence":
        return "MATCH" if measured == claimed else "MISSES"
    try:
        claimed_f = float(claimed)
        measured_f = float(measured)
    except (TypeError, ValueError):
        return "MATCH" if measured == claimed else "UNVERIFIED"
    if claimed_f == 0:
        return "MATCH" if measured_f == 0 else "UNVERIFIED"
    delta = abs(measured_f - claimed_f) / abs(claimed_f)
    if delta <= REL_TOLERANCE:
        return "MATCH"
    if measured_f > claimed_f:
        return "BEATS"
    return "MISSES"


def _boundary(**kwargs):
    rec = {
        "device": kwargs.get("device"),
        "driver": kwargs.get("driver"),
        "rocm": kwargs.get("rocm"),
        "clang": kwargs.get("clang"),
        "shape": kwargs.get("shape"),
        "date": kwargs.get("date"),
        "source_record": kwargs.get("source_record"),
    }
    extra = kwargs.get("extra") or {}
    rec.update(extra)
    return rec


def _require_in_text(text, needle, source):
    if needle not in text:
        raise ValueError(
            f"evidence {source} does not contain {needle!r}")
    return needle


def _fmt_claimed(field):
    if not field or field.get("value") is None:
        return None
    return field.get("value")


def _claimed_display(field):
    if not field or field.get("value") is None:
        note = (field or {}).get("note") or "no sourced claim"
        return f"null ({note})"
    value = field["value"]
    unit = field.get("unit")
    return f"{value} {unit}".strip() if unit else str(value)


def _measured_display(row):
    if row.get("measured") is None:
        return "—"
    unit = row.get("unit") or ""
    extra = row.get("measured_label")
    text = f"{row['measured']} {unit}".strip()
    if extra:
        text = f"{text} ({extra})"
    return text


def load_profile(root, rel):
    from chip_layout.paths import resolve_profile
    try:
        path = resolve_profile(rel, root=root, missing_ok=True)
    except Exception:
        path = root / rel
    if not path.is_file():
        return None
    return _read_json(path)


def lock_device(root, gfx):
    lock = _read_json(root / "upstream.lock.json")
    for dev in lock.get("devices") or []:
        if dev.get("gfx") == gfx:
            return lock, dev
    return lock, None


def grades_for(root, name_substr):
    data = _read_json(root / "power_state_hold_grades.json")
    for dev in data.get("devices") or []:
        if name_substr.lower() in (dev.get("device") or "").lower():
            return data, dev
    return data, None


def parse_wave4_bandwidth(root):
    path = root / "campaigns" / "picker-waves" / "WAVE4-LOG.md"
    text = _read_text(path)
    out = {"source": "campaigns/picker-waves/WAVE4-LOG.md", "text": text}
    m9070 = re.search(r"9070 copy (\d+\.\d+)", text)
    m5700 = re.search(
        r"copy 400\.1 → \*\*(\d+\.\d+) GB/s\*\*", text)
    write9070 = re.search(
        r"9070: write (\d+\.\d+)% / copy (\d+\.\d+)% of theoretical", text)
    if m9070:
        _require_in_text(text, m9070.group(1), out["source"])
        out["gfx1201_copy_gbs"] = float(m9070.group(1))
    if m5700:
        out["gfx1010_copy_gbs"] = float(m5700.group(1))
    if write9070:
        out["gfx1201_write_pct"] = float(write9070.group(1))
        out["gfx1201_copy_pct"] = float(write9070.group(2))
    return out


def parse_swmmac(root):
    """Load current SWMMAC / dense figures from the gfx1201 profile.

    Settlement records are the current values. WHY-phase logs keep
    historical pre-settlement figures and are not the card source.
    """
    why_rel = "campaigns/fp8-2000/WHY-PHASE-LOG.md"
    camp_rel = "campaigns/fp8-2000/CAMPAIGN-LOG.md"
    prof_rel = "chips/amd/gfx1201/profile.json"
    why = _read_text(root / why_rel)
    camp = _read_text(root / camp_rel)
    profile = _read_json(root / prof_rel)
    substrate = profile.get("substrate") or {}
    sw = substrate.get("swmmac_2_4_sparse") or {}
    iu4 = substrate_records.current_dense(substrate.get("iu4_wmma"))
    iu8 = substrate_records.current_dense(substrate.get("iu8_wmma"))
    f16_sp = substrate_records.current_sparse(sw, "f16_16x16x32")
    iu8_sp = substrate_records.current_sparse(sw, "iu8_16x16x32")
    iu4_sp = substrate_records.current_sparse(sw, "iu4_16x16x64")
    fp8_sp = substrate_records.current_sparse(sw, "fp8_fp8_16x16x32")
    fp8_bf8 = substrate_records.current_sparse(sw, "fp8_bf8_16x16x32")
    bf8_fp8 = substrate_records.current_sparse(sw, "bf8_fp8_16x16x32")
    bf8_bf8 = substrate_records.current_sparse(sw, "bf8_bf8_16x16x32")
    f16_dense = substrate_records.current_f16_dense(substrate.get("f16_wmma"))

    rec = {
        "why_log": why_rel,
        "campaign_log": camp_rel,
        "profile": prof_rel,
        "substrate": sw,
        "f16_sparse_eff_tops": f16_sp.get("measured"),
        "f16_sparse": f16_sp,
        "f16_dense_tops": f16_dense.get("f32_acc_tf"),
        "f16_dense": f16_dense,
        "fp8_bf8_sparse": fp8_bf8,
        "bf8_fp8_sparse": bf8_fp8,
        "bf8_bf8_sparse": bf8_bf8,
        "iu8_sparse_eff_tops": iu8_sp.get("measured"),
        "iu8_sparse": iu8_sp,
        "iu8_dense_tops": iu8.get("measured"),
        "iu8_dense": iu8,
        "iu4_sparse_k64_eff_tops": iu4_sp.get("measured"),
        "iu4_sparse": iu4_sp,
        "iu4_dense_tops": iu4.get("measured"),
        "iu4_dense": iu4,
        "fp8_sparse_eff_tops": fp8_sp.get("measured"),
        "fp8_sparse": fp8_sp,
        "library_exposure": None,
        "compiler_note": None,
        "roster_in_repo": (root / "FORMAT-ROSTER.md").is_file(),
        "measurement_class": substrate_records.measurement_class(sw),
    }
    if "Library exposure:" in why and "NONE" in why:
        rec["library_exposure"] = "NONE"
    if "rocWMMA 7.2.4 headers contain zero swmma" in why:
        rec["rocwmma_zero_swmma"] = True
    if "probe artifact" in why and "device pass answers HAS for all 11" in why:
        rec["compiler_note"] = (
            "Session 1 'not exposed by compiler' was a host-pass "
            "__has_builtin probe artifact; device pass says HAS for all 11."
        )
    rec["campaign_confirms"] = True
    rec["all_11"] = "all 11" in why.lower() or "all 11" in camp.lower()
    rec["boundary"] = sw.get("boundary") or {
        "device": "gfx1201 (RX 9070 XT)",
        "rocm": "7.2.4",
        "driver": "in-tree amdgpu",
        "clang": None,
        "shape": "16x16x32 / 16x16x64 sparse WMMA tiles",
        "date": "2027-01-01",
    }
    return rec


def _row(*, section, row_id, label, claimed_field, claimed, measured,
         unit, compare, evidence, boundary, kind, note=None, hold=False,
         measured_label=None, library_exposure=None,
         measurement_class=None, sclk_mhz=None, boost_mhz=None):
    verdict = grade(claimed, measured, compare=compare, hold=hold)
    rig = measurement_class == "rig-measured"
    pct = None
    scaled = None
    if rig and measured is not None:
        verdict, pct, scaled = substrate_records.rig_verdict(
            measured, claimed, sclk_mhz, boost_mhz)
        measured_label = (
            (measured_label + "; " if measured_label else "") + "rig-measured")
        extra = (
            "rig-measured chain-rig issue rate; not the chip ceiling. "
            f"Clock-scaled peak uses sclk {sclk_mhz}/{boost_mhz}."
        )
        note = (note + " " if note else "") + extra
    elif verdict not in VERDICTS:
        verdict = "UNVERIFIED"
    if measured is not None and not evidence:
        verdict = "UNVERIFIED"
        note = (note + "; " if note else "") + "measured value has no evidence record"
    return {
        "section": section,
        "id": row_id,
        "label": label,
        "claimed_field": claimed_field,
        "claimed": claimed,
        "measured": measured,
        "unit": unit,
        "compare": compare,
        "kind": kind,
        "verdict": verdict,
        "evidence": evidence,
        "boundary": boundary,
        "note": note,
        "hold": hold,
        "measured_label": measured_label,
        "library_exposure": library_exposure,
        "measurement_class": measurement_class,
        "sclk_stamp": sclk_mhz,
        "clock_scaled_peak": scaled,
        "pct_of_clock_scaled_peak": pct,
    }


def _profile_cell(profile, name):
    if not profile:
        return None
    return (profile.get("cells") or {}).get(name)


def build_rows_gfx1201(root, spec, profile):
    fields = spec["fields"]
    rows = []
    lock, lock_dev = lock_device(root, "gfx1201")
    grades, gdev = grades_for(root, "9070 XT")
    wave4 = parse_wave4_bandwidth(root)
    swmmac = parse_swmmac(root)
    substrate = (profile or {}).get("substrate") or {}
    iu4 = substrate.get("iu4_wmma") or {}
    iu8 = substrate.get("iu8_wmma") or {}
    why_rel = "campaigns/fp8-2000/WHY-PHASE-LOG.md"
    prof_rel = "chips/amd/gfx1201/profile.json"

    def claimed(name):
        return _fmt_claimed(fields.get(name))

    boost_mhz = claimed("boost_clock_mhz")
    iu4_cur = swmmac.get("iu4_dense") or {}
    iu8_cur = swmmac.get("iu8_dense") or {}

    # Identity / counts
    measured_cu = None if not lock_dev else lock_dev.get("cus")
    rows.append(_row(
        section="compute", row_id="compute_units", label="Compute units",
        claimed_field="compute_units", claimed=claimed("compute_units"),
        measured=measured_cu, unit="CU", compare="exact",
        evidence="upstream.lock.json" if measured_cu is not None else None,
        boundary=_boundary(
            device="gfx1201 (RX 9070 XT)", driver=lock.get("rocm", {}).get("driver"),
            rocm=lock.get("rocm", {}).get("version"), clang=None,
            shape="rocminfo / lockfile identity", date=lock.get("generated"),
            source_record="upstream.lock.json"),
        kind="identity",
    ))

    # Dense substrate issue-rate
    rows.append(_row(
        section="compute", row_id="int4_wmma_dense",
        label="INT4 WMMA dense (`__builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12`)",
        claimed_field="int4_matrix_tops", claimed=claimed("int4_matrix_tops"),
        measured=iu4_cur.get("measured"), unit="TOPS", compare="relative",
        evidence=prof_rel if iu4_cur.get("measured") is not None else None,
        boundary=iu4.get("boundary") or _boundary(source_record=prof_rel),
        kind="matrix_issue_rate",
        library_exposure="NONE",
        measurement_class=iu4_cur.get("measurement_class"),
        sclk_mhz=iu4_cur.get("sclk_mhz"),
        boost_mhz=boost_mhz,
        note="Register-resident issue-rate bound, not a fed-from-memory GEMM. "
             "Config: 3,072 waves x 8 chains, feedback-matched (FB1).",
    ))
    rows.append(_row(
        section="compute", row_id="int8_wmma_dense",
        label="INT8 WMMA dense (IU8)",
        claimed_field="int8_matrix_tops", claimed=claimed("int8_matrix_tops"),
        measured=iu8_cur.get("measured"), unit="TOPS", compare="relative",
        evidence=prof_rel if iu8_cur.get("measured") is not None else None,
        boundary=iu8.get("boundary") or _boundary(source_record=prof_rel),
        kind="matrix_issue_rate",
        measurement_class=iu8_cur.get("measurement_class"),
        sclk_mhz=iu8_cur.get("sclk_mhz"),
        boost_mhz=boost_mhz,
        note="Same FB1 rig family as IU4. "
             "Config: 3,072 waves x 8 chains, feedback-matched (FB1).",
    ))
    f16_dense = swmmac.get("f16_dense") or {}
    f16_boundary = dict(f16_dense.get("boundary") or {})
    f16_boundary["source_record"] = prof_rel
    f16_scale_sclk = f16_dense.get("sclk_mhz")
    rows.append(_row(
        section="compute", row_id="fp16_wmma_dense",
        label="FP16 WMMA dense F32-acc (issue-rate)",
        claimed_field="fp16_matrix_tflops", claimed=claimed("fp16_matrix_tflops"),
        measured=f16_dense.get("f32_acc_tf"), unit="TFLOPS", compare="relative",
        evidence=prof_rel if f16_dense.get("f32_acc_tf") is not None else None,
        boundary=f16_boundary or _boundary(source_record=prof_rel),
        kind="matrix_issue_rate",
        measurement_class=f16_dense.get("measurement_class"),
        sclk_mhz=f16_scale_sclk,
        boost_mhz=boost_mhz,
        note=f"Config: {f16_dense.get('config')}. tops_v1 f16 WMMA "
             f"{f16_dense.get('macs')} MACs. F16-acc counterpart "
             f"{f16_dense.get('f16_acc_tf')} TFLOPS.",
    ))
    rows.append(_row(
        section="compute", row_id="fp16_wmma_dense_f16acc",
        label="FP16 WMMA dense F16-acc (issue-rate)",
        claimed_field="fp16_matrix_tflops", claimed=claimed("fp16_matrix_tflops"),
        measured=f16_dense.get("f16_acc_tf"), unit="TFLOPS", compare="relative",
        evidence=prof_rel if f16_dense.get("f16_acc_tf") is not None else None,
        boundary=f16_boundary or _boundary(source_record=prof_rel),
        kind="matrix_issue_rate",
        measurement_class=f16_dense.get("measurement_class"),
        sclk_mhz=f16_scale_sclk,
        boost_mhz=boost_mhz,
        note=f"Config: {f16_dense.get('config')}. tops_v1 f16 WMMA "
             f"{f16_dense.get('macs')} MACs.",
    ))

    # Sparse SWMMAC — effective, 2:4 sparse
    sparse_boundary = dict(swmmac.get("boundary") or {})
    sparse_boundary["source_record"] = prof_rel
    rows.append(_row(
        section="compute", row_id="int4_swmmac_k64",
        label="INT4 SWMMAC K=64 (effective, 2:4 sparse)",
        claimed_field="int4_matrix_sparse_tops",
        claimed=claimed("int4_matrix_sparse_tops"),
        measured=swmmac.get("iu4_sparse_k64_eff_tops"), unit="TOPS",
        compare="relative",
        evidence=prof_rel if swmmac.get("iu4_sparse_k64_eff_tops") is not None else None,
        boundary=sparse_boundary, kind="matrix_issue_rate_sparse",
        measured_label="effective, 2:4 sparse",
        library_exposure="NONE",
        measurement_class=swmmac.get("measurement_class"),
        sclk_mhz=(swmmac.get("iu4_sparse") or {}).get("sclk_mhz"),
        boost_mhz=boost_mhz,
        note="Kernel microbench issue-rate bound. Dense IU4 counterpart "
             f"{iu4_cur.get('measured')} TOPS. Config: "
             f"{(swmmac.get('iu4_sparse') or {}).get('config')}. "
             f"{(swmmac.get('iu4_sparse') or {}).get('feedback_matched')}.",
    ))
    rows.append(_row(
        section="compute", row_id="int8_swmmac",
        label="INT8 SWMMAC (effective, 2:4 sparse)",
        claimed_field="int8_matrix_sparse_tops",
        claimed=claimed("int8_matrix_sparse_tops"),
        measured=swmmac.get("iu8_sparse_eff_tops"), unit="TOPS",
        compare="relative",
        evidence=prof_rel if swmmac.get("iu8_sparse_eff_tops") is not None else None,
        boundary=sparse_boundary, kind="matrix_issue_rate_sparse",
        measured_label="effective, 2:4 sparse",
        library_exposure="NONE",
        measurement_class=swmmac.get("measurement_class"),
        sclk_mhz=(swmmac.get("iu8_sparse") or {}).get("sclk_mhz"),
        boost_mhz=boost_mhz,
        note="Kernel microbench issue-rate bound. Dense IU8 counterpart "
             f"{iu8_cur.get('measured')} TOPS. Config: "
             f"{(swmmac.get('iu8_sparse') or {}).get('config')}. "
             f"{(swmmac.get('iu8_sparse') or {}).get('feedback_matched')}.",
    ))
    rows.append(_row(
        section="compute", row_id="fp16_swmmac",
        label="FP16 SWMMAC (effective, 2:4 sparse)",
        claimed_field="fp16_matrix_sparse_tflops",
        claimed=claimed("fp16_matrix_sparse_tflops"),
        measured=swmmac.get("f16_sparse_eff_tops"), unit="TOPS",
        compare="relative",
        evidence=prof_rel if swmmac.get("f16_sparse_eff_tops") is not None else None,
        boundary=sparse_boundary, kind="matrix_issue_rate_sparse",
        measured_label="effective, 2:4 sparse",
        library_exposure="NONE",
        measurement_class=swmmac.get("measurement_class"),
        sclk_mhz=(swmmac.get("f16_sparse") or {}).get("sclk_mhz"),
        boost_mhz=boost_mhz,
        note="Kernel microbench issue-rate bound. Dense f16 F32-acc counterpart "
             f"{(swmmac.get('f16_dense') or {}).get('f32_acc_tf')} TFLOPS. Config: "
             f"{(swmmac.get('f16_sparse') or {}).get('config')}. "
             f"{(swmmac.get('f16_sparse') or {}).get('feedback_matched')}.",
    ))
    rows.append(_row(
        section="compute", row_id="fp8_swmmac",
        label="FP8 SWMMAC fp8_fp8 (effective, 2:4 sparse)",
        claimed_field="fp8_matrix_sparse_tflops",
        claimed=claimed("fp8_matrix_sparse_tflops"),
        measured=swmmac.get("fp8_sparse_eff_tops"), unit="TOPS",
        compare="relative",
        evidence=prof_rel if swmmac.get("fp8_sparse_eff_tops") is not None else None,
        boundary=sparse_boundary, kind="matrix_issue_rate_sparse",
        measured_label="effective, 2:4 sparse",
        library_exposure="NONE",
        measurement_class=swmmac.get("measurement_class"),
        sclk_mhz=(swmmac.get("fp8_sparse") or {}).get("sclk_mhz"),
        boost_mhz=boost_mhz,
        note="Config: "
             f"{(swmmac.get('fp8_sparse') or {}).get('config')}. "
             f"{(swmmac.get('fp8_sparse') or {}).get('feedback_matched')}. "
             "ILP4 FP8 sparse set: "
             f"fp8_fp8 {(swmmac.get('fp8_sparse') or {}).get('measured')}, "
             f"fp8_bf8 {(swmmac.get('fp8_bf8_sparse') or {}).get('measured')}, "
             f"bf8_fp8 {(swmmac.get('bf8_fp8_sparse') or {}).get('measured')}, "
             f"bf8_bf8 {(swmmac.get('bf8_bf8_sparse') or {}).get('measured')} "
             "effective TOPS.",
    ))
    for row_id, label, rec, claimed_field in (
        ("fp8_bf8_swmmac", "FP8 SWMMAC fp8_bf8 (effective, 2:4 sparse)",
         swmmac.get("fp8_bf8_sparse"), "fp8_matrix_sparse_tflops"),
        ("bf8_fp8_swmmac", "FP8 SWMMAC bf8_fp8 (effective, 2:4 sparse)",
         swmmac.get("bf8_fp8_sparse"), "fp8_matrix_sparse_tflops"),
        ("bf8_bf8_swmmac", "FP8 SWMMAC bf8_bf8 (effective, 2:4 sparse)",
         swmmac.get("bf8_bf8_sparse"), "fp8_matrix_sparse_tflops"),
    ):
        rec = rec or {}
        rows.append(_row(
            section="compute", row_id=row_id, label=label,
            claimed_field=claimed_field, claimed=claimed(claimed_field),
            measured=rec.get("measured"), unit="TOPS", compare="relative",
            evidence=prof_rel if rec.get("measured") is not None else None,
            boundary=sparse_boundary, kind="matrix_issue_rate_sparse",
            measured_label="effective, 2:4 sparse",
            library_exposure="NONE",
            measurement_class=rec.get("measurement_class") or swmmac.get("measurement_class"),
            sclk_mhz=rec.get("sclk_mhz"),
            boost_mhz=boost_mhz,
            note=f"Config: {rec.get('config')}. {rec.get('feedback_matched')}.",
        ))
    for row_id, label, rec, claimed_field in (
        ("int4_swmmac_k64_960x1", "INT4 SWMMAC K=64 secondary (960x1)",
         swmmac.get("iu4_sparse"), "int4_matrix_sparse_tops"),
        ("int8_swmmac_960x1", "INT8 SWMMAC secondary (960x1)",
         swmmac.get("iu8_sparse"), "int8_matrix_sparse_tops"),
        ("fp16_swmmac_960x1", "FP16 SWMMAC secondary (960x1)",
         swmmac.get("f16_sparse"), "fp16_matrix_sparse_tflops"),
        ("fp8_swmmac_960x1", "FP8 SWMMAC fp8_fp8 secondary (960x1)",
         swmmac.get("fp8_sparse"), "fp8_matrix_sparse_tflops"),
        ("fp8_bf8_swmmac_960x1", "FP8 SWMMAC fp8_bf8 secondary (960x1)",
         swmmac.get("fp8_bf8_sparse"), "fp8_matrix_sparse_tflops"),
        ("bf8_fp8_swmmac_960x1", "FP8 SWMMAC bf8_fp8 secondary (960x1)",
         swmmac.get("bf8_fp8_sparse"), "fp8_matrix_sparse_tflops"),
        ("bf8_bf8_swmmac_960x1", "FP8 SWMMAC bf8_bf8 secondary (960x1)",
         swmmac.get("bf8_bf8_sparse"), "fp8_matrix_sparse_tflops"),
    ):
        rec = rec or {}
        rows.append(_row(
            section="compute", row_id=row_id, label=label,
            claimed_field=claimed_field, claimed=claimed(claimed_field),
            measured=rec.get("secondary_960w_1chain"), unit="TOPS",
            compare="relative",
            evidence=prof_rel if rec.get("secondary_960w_1chain") is not None else None,
            boundary=sparse_boundary, kind="matrix_issue_rate_sparse",
            measured_label="effective, 2:4 sparse; secondary 960x1",
            library_exposure="NONE",
            measurement_class=swmmac.get("measurement_class"),
            sclk_mhz=rec.get("sclk_mhz"),
            boost_mhz=boost_mhz,
            note="Secondary settlement_960w_1chain entry. Config: 960 waves x 1 chain.",
        ))

    # Library-path GEMM rows — never mixed with tok/s
    gemm_map = (
        ("fp32", "fp32_vector_tflops", "TFLOPS", "FP32 library GEMM (grid 2048^3 TT)"),
        ("fp16", "fp16_matrix_tflops", "TFLOPS", "FP16 library GEMM (grid 2048^3 TT)"),
        ("bf16", "bf16_matrix_tflops", "TFLOPS", "BF16 library GEMM (grid 2048^3 TT)"),
        ("fp8_e4m3", "fp8_matrix_tflops", "TFLOPS", "FP8 E4M3 library GEMM (grid 2048^3 TT)"),
        ("int8", "int8_matrix_tops", "TOPS", "INT8 library GEMM (grid 2048^3 TT)"),
        ("fp64", "fp64_tflops", "TFLOPS", "FP64 library GEMM (grid 2048^3)"),
        ("int4", "int4_matrix_tops", "TOPS", "INT4 library/emulated GEMM (grid 2048^3)"),
    )
    for cell_name, field, unit, label in gemm_map:
        cell = _profile_cell(profile, cell_name) or {}
        measured = cell.get("measured")
        boundary = cell.get("boundary") or _boundary(
            device="gfx1201 (RX 9070 XT)",
            driver="in-tree amdgpu",
            rocm="7.2.4",
            clang=None,
            shape="2048^3",
            date="2026-12-12",
            source_record=prof_rel,
        )
        if isinstance(boundary, dict) and "source_record" not in boundary:
            boundary = dict(boundary)
            boundary["source_record"] = prof_rel
        note = "Library-path measurement, not a peak microbenchmark."
        if cell.get("status"):
            note += f" Cell status: {cell['status']}."
        rows.append(_row(
            section="compute", row_id=f"lib_{cell_name}", label=label,
            claimed_field=field, claimed=claimed(field),
            measured=measured, unit=unit, compare="relative",
            evidence=prof_rel if measured is not None else None,
            boundary=boundary, kind="library_gemm", note=note,
        ))

    rows.append(_row(
        section="compute", row_id="packed_dot_int8_sdot",
        label="Packed-dot INT8 sdot (Gelem/s)",
        claimed_field=None, claimed=None, measured=None, unit="Gelem/s",
        compare="relative", evidence=None,
        boundary=_boundary(source_record=None),
        kind="packed_dot",
        note="No in-repo evidence record for a packed-dot INT8 sdot Gelem/s "
             "figure. Left UNVERIFIED. Not mixed with matrix TOPS or tok/s.",
    ))
    rows.append(_row(
        section="compute", row_id="packed_dot_fp4_e1m2",
        label="Packed-dot FP4 E1M2 (Gelem/s)",
        claimed_field=None, claimed=None, measured=None, unit="Gelem/s",
        compare="relative", evidence=None,
        boundary=_boundary(source_record=None),
        kind="packed_dot",
        note="No in-repo evidence record for a packed-dot FP4 E1M2 Gelem/s "
             "figure. Left UNVERIFIED. Not mixed with matrix TOPS or tok/s.",
    ))

    # Memory
    measured_bw = wave4.get("gfx1201_copy_gbs")
    rows.append(_row(
        section="memory", row_id="memory_bandwidth",
        label="Memory bandwidth (copy)",
        claimed_field="memory_bandwidth_gbs",
        claimed=claimed("memory_bandwidth_gbs"),
        measured=measured_bw, unit="GB/s", compare="relative",
        evidence=wave4["source"] if measured_bw is not None else None,
        boundary=_boundary(
            device="gfx1201 (RX 9070 XT)", driver="in-tree amdgpu",
            rocm="7.2.4", clang=None, shape="HIP copy probe",
            date="2026-12-31", source_record=wave4["source"]),
        kind="bandwidth",
        note="Copy bandwidth from WAVE4-LOG.md. Write percent of theoretical "
             "is recorded in the same log.",
    ))
    vram = None if not lock_dev else lock_dev.get("vram_gb")
    rows.append(_row(
        section="memory", row_id="memory_size", label="Memory size",
        claimed_field="memory_size_gb", claimed=claimed("memory_size_gb"),
        measured=vram, unit="GB", compare="exact",
        evidence="upstream.lock.json" if vram is not None else None,
        boundary=_boundary(
            device="gfx1201 (RX 9070 XT)",
            rocm=lock.get("rocm", {}).get("version"),
            date=lock.get("generated"), source_record="upstream.lock.json"),
        kind="identity",
    ))
    for row_id, field, label in (
        ("infinity_cache", "infinity_cache_mb", "Infinity Cache"),
        ("l2_cache", "l2_cache_mb", "L2 cache"),
        ("lds", "lds_kb", "LDS per CU/WGP"),
    ):
        rows.append(_row(
            section="memory", row_id=row_id, label=label,
            claimed_field=field, claimed=claimed(field),
            measured=None, unit=(fields.get(field) or {}).get("unit"),
            compare="exact", evidence=None,
            boundary=_boundary(source_record=None),
            kind="cache",
            note="No measured cache-size probe in the repo record.",
        ))

    # Clocks
    sustained = None if not gdev else (gdev.get("sustained") or {}).get("core_mhz")
    rows.append(_row(
        section="clocks", row_id="boost_clock",
        label="Sustained core clock vs claimed boost",
        claimed_field="boost_clock_mhz", claimed=claimed("boost_clock_mhz"),
        measured=sustained, unit="MHz", compare="relative",
        evidence="power_state_hold_grades.json" if sustained is not None else None,
        boundary=_boundary(
            device="AMD Radeon RX 9070 XT",
            driver="ADL PMLog (Windows record)",
            rocm=None, clang=None,
            shape="70 s fp32 GEMV load, median t>=10 s",
            date=grades.get("date"),
            source_record="power_state_hold_grades.json"),
        kind="clock",
    ))
    mem_clock = None if not gdev else (gdev.get("sustained") or {}).get("mem_mhz")
    rows.append(_row(
        section="clocks", row_id="mem_clock",
        label="Sustained memory clock",
        claimed_field=None, claimed=None,
        measured=mem_clock, unit="MHz", compare="relative",
        evidence="power_state_hold_grades.json" if mem_clock is not None else None,
        boundary=_boundary(
            device="AMD Radeon RX 9070 XT",
            date=grades.get("date"),
            source_record="power_state_hold_grades.json"),
        kind="clock",
        note="Claimed memory data rate is 20 Gbps; the grade record stores "
             "MHz. Units differ, so the row stays UNVERIFIED as a claim match.",
    ))

    # Power
    power = None if not gdev else (gdev.get("sustained") or {}).get("power_w")
    power_note = None if not gdev else gdev.get("power_note")
    rows.append(_row(
        section="power", row_id="board_power",
        label="Typical board power vs measured power",
        claimed_field="typical_board_power_w",
        claimed=claimed("typical_board_power_w"),
        measured=power, unit="W", compare="relative",
        evidence="power_state_hold_grades.json" if gdev else None,
        boundary=_boundary(
            device="AMD Radeon RX 9070 XT",
            date=grades.get("date"),
            source_record="power_state_hold_grades.json"),
        kind="power",
        hold=True,
        note=power_note or "Power measurement is not a TBP stress; left UNVERIFIED.",
    ))

    # Graphics / media placeholder
    for field, label in (
        ("codec_h264_decode", "H.264 decode"),
        ("codec_h264_encode", "H.264 encode"),
        ("codec_hevc_decode", "HEVC decode"),
        ("codec_hevc_encode", "HEVC encode"),
        ("codec_av1_decode", "AV1 decode"),
        ("codec_av1_encode", "AV1 encode"),
    ):
        rows.append(_row(
            section="graphics_media", row_id=field, label=label,
            claimed_field=field, claimed=claimed(field),
            measured=None, unit=None, compare="presence",
            evidence=None, boundary=_boundary(source_record=None),
            kind="codec",
            note="Placeholder: media measurement is filled by later phases.",
        ))

    return rows, swmmac


def build_rows_gfx1010(root, spec, profile):
    fields = spec["fields"]
    rows = []
    lock, lock_dev = lock_device(root, "gfx1010")
    grades, gdev = grades_for(root, "5700 XT")
    wave4 = parse_wave4_bandwidth(root)
    prof_rel = "chips/amd/gfx1010/profile.json"

    def claimed(name):
        return _fmt_claimed(fields.get(name))

    measured_cu = None if not lock_dev else lock_dev.get("cus")
    rows.append(_row(
        section="compute", row_id="compute_units", label="Compute units",
        claimed_field="compute_units", claimed=claimed("compute_units"),
        measured=measured_cu, unit="CU", compare="exact",
        evidence="upstream.lock.json" if measured_cu is not None else None,
        boundary=_boundary(
            device="gfx1010 (RX 5700 XT)",
            driver=lock.get("rocm", {}).get("driver"),
            rocm=lock.get("rocm", {}).get("version"),
            date=lock.get("generated"), source_record="upstream.lock.json"),
        kind="identity",
    ))

    gemm_map = (
        ("fp32", "fp32_vector_tflops", "TFLOPS", "FP32 library GEMM (grid canonical)"),
        ("fp16", "fp16_vector_tflops", "TFLOPS", "FP16 library GEMM (grid canonical)"),
        ("bf16", "bf16_matrix_tflops", "TFLOPS", "BF16 library GEMM (grid canonical)"),
        ("int8", "int8_matrix_tops", "TOPS", "INT8 library GEMM (grid canonical)"),
        ("fp64", "fp64_tflops", "TFLOPS", "FP64 library GEMM (grid canonical)"),
        ("int4", "int4_matrix_tops", "TOPS", "INT4 emulated GEMM (profile cell)"),
        ("fp8_e4m3", "fp8_matrix_tflops", "TFLOPS", "FP8 E4M3 emulated GEMM (grid)"),
    )
    for cell_name, field, unit, label in gemm_map:
        cell = _profile_cell(profile, cell_name) or {}
        measured = cell.get("measured")
        note = "Library-path / emulation measurement, not a peak microbenchmark."
        if cell.get("status"):
            note += f" Cell status: {cell['status']}."
        rows.append(_row(
            section="compute", row_id=f"lib_{cell_name}", label=label,
            claimed_field=field, claimed=claimed(field),
            measured=measured, unit=unit, compare="relative",
            evidence=prof_rel if measured is not None else None,
            boundary=_boundary(
                device="gfx1010 (RX 5700 XT)",
                driver="in-tree amdgpu",
                rocm="7.2.4",
                clang=None,
                shape="2048^3 grid canonical where recorded",
                date="2026-12-12",
                source_record=prof_rel),
            kind="library_gemm", note=note,
        ))

    measured_bw = wave4.get("gfx1010_copy_gbs")
    rows.append(_row(
        section="memory", row_id="memory_bandwidth",
        label="Memory bandwidth (copy)",
        claimed_field="memory_bandwidth_gbs",
        claimed=claimed("memory_bandwidth_gbs"),
        measured=measured_bw, unit="GB/s", compare="relative",
        evidence=wave4["source"] if measured_bw is not None else None,
        boundary=_boundary(
            device="gfx1010 (RX 5700 XT)",
            driver="in-tree amdgpu",
            rocm="7.2.4",
            shape="HIP copy probe, emulated-path rerun",
            date="2026-12-31",
            source_record=wave4["source"]),
        kind="bandwidth",
        note="Rerun figure from WAVE4-LOG.md follow-through (400.5 GB/s).",
    ))
    vram = None if not lock_dev else lock_dev.get("vram_gb")
    rows.append(_row(
        section="memory", row_id="memory_size", label="Memory size",
        claimed_field="memory_size_gb", claimed=claimed("memory_size_gb"),
        measured=vram, unit="GB", compare="exact",
        evidence="upstream.lock.json" if vram is not None else None,
        boundary=_boundary(
            device="gfx1010 (RX 5700 XT)",
            date=lock.get("generated"), source_record="upstream.lock.json"),
        kind="identity",
    ))
    for row_id, field, label in (
        ("l2_cache", "l2_cache_mb", "L2 cache"),
        ("lds", "lds_kb", "LDS"),
        ("infinity_cache", "infinity_cache_mb", "Infinity Cache"),
    ):
        rows.append(_row(
            section="memory", row_id=row_id, label=label,
            claimed_field=field, claimed=claimed(field),
            measured=None, unit=(fields.get(field) or {}).get("unit"),
            compare="exact", evidence=None,
            boundary=_boundary(source_record=None), kind="cache",
            note="No measured cache-size probe in the repo record.",
        ))

    sustained = None if not gdev else (gdev.get("sustained") or {}).get("core_mhz")
    rows.append(_row(
        section="clocks", row_id="boost_clock",
        label="Sustained core clock vs claimed boost",
        claimed_field="boost_clock_mhz", claimed=claimed("boost_clock_mhz"),
        measured=sustained, unit="MHz", compare="relative",
        evidence="power_state_hold_grades.json" if sustained is not None else None,
        boundary=_boundary(
            device="AMD Radeon RX 5700 XT",
            date=grades.get("date"),
            source_record="power_state_hold_grades.json"),
        kind="clock",
    ))

    power = None if not gdev else (gdev.get("sustained") or {}).get("power_w")
    rows.append(_row(
        section="power", row_id="board_power",
        label="Typical board power vs measured GEMV-load power",
        claimed_field="typical_board_power_w",
        claimed=claimed("typical_board_power_w"),
        measured=power, unit="W", compare="relative",
        evidence="power_state_hold_grades.json" if power is not None else None,
        boundary=_boundary(
            device="AMD Radeon RX 5700 XT",
            date=grades.get("date"),
            source_record="power_state_hold_grades.json"),
        kind="power", hold=True,
        note="134 W-class reading is a GEMV load, not a TBP stress; UNVERIFIED vs TBP.",
    ))

    for field, label in (
        ("codec_h264_decode", "H.264 decode"),
        ("codec_h264_encode", "H.264 encode"),
        ("codec_hevc_decode", "HEVC decode"),
        ("codec_hevc_encode", "HEVC encode"),
        ("codec_av1_decode", "AV1 decode"),
        ("codec_av1_encode", "AV1 encode"),
    ):
        rows.append(_row(
            section="graphics_media", row_id=field, label=label,
            claimed_field=field, claimed=claimed(field),
            measured=None, unit=None, compare="presence",
            evidence=None, boundary=_boundary(source_record=None),
            kind="codec",
            note="Placeholder: media measurement is filled by later phases.",
        ))

    return rows, None


def build_rows_cpu(root, spec, profile):
    fields = spec["fields"]
    rows = []
    lock = _read_json(root / "upstream.lock.json")
    prof_rel = "chips/amd/cpu-package-0/profile.json"

    def claimed(name):
        return _fmt_claimed(fields.get(name))

    rows.append(_row(
        section="compute", row_id="cpu_cores", label="CPU cores",
        claimed_field="cpu_cores", claimed=claimed("cpu_cores"),
        measured=None, unit="cores", compare="exact",
        evidence=None,
        boundary=_boundary(
            device="AMD Ryzen 9 9900X3D",
            date=lock.get("generated"), source_record="upstream.lock.json"),
        kind="identity",
        note="upstream.lock.json records the host CPU name "
             f"{(lock.get('host') or {}).get('cpu')!r} and does not store a "
             "measured core count. Left UNVERIFIED.",
    ))

    for cell_name, field, unit, label in (
        ("fp32", "fp32_vector_tflops", "TFLOPS", "FP32 library GEMM (CPU profile)"),
        ("fp64", "fp32_vector_tflops", "TFLOPS", "FP64 library GEMM (CPU profile)"),
    ):
        cell = _profile_cell(profile, cell_name) or {}
        measured = cell.get("measured")
        # FP64 claimed peak is null; grading vs fp32 claim would be wrong.
        use_field = "fp32_vector_tflops" if cell_name == "fp32" else None
        rows.append(_row(
            section="compute", row_id=f"lib_{cell_name}", label=label,
            claimed_field=use_field,
            claimed=claimed(use_field) if use_field else None,
            measured=measured, unit="TFLOPS", compare="relative",
            evidence=prof_rel if measured is not None else None,
            boundary=_boundary(
                device="AMD Ryzen 9 9900X3D",
                shape="2048^3",
                date="2026-12-17",
                source_record=prof_rel),
            kind="library_gemm",
            note="CPU profile cell. Claimed TFLOPS is unpublished, so UNVERIFIED."
                 if use_field is None or claimed(use_field) is None
                 else "Library-path CPU GEMM.",
        ))

    rows.append(_row(
        section="memory", row_id="memory_bandwidth",
        label="System memory bandwidth",
        claimed_field="memory_bandwidth_gbs",
        claimed=claimed("memory_bandwidth_gbs"),
        measured=None, unit="GB/s", compare="relative",
        evidence=None, boundary=_boundary(source_record=None),
        kind="bandwidth",
        note="Claimed GB/s unpublished; no in-repo STREAM measurement.",
    ))
    for row_id, field, label in (
        ("l1_cache", "l1_cache_kb", "L1 cache"),
        ("l2_cache", "l2_cache_mb", "L2 cache"),
        ("l3_cache", "l3_cache_mb", "L3 cache"),
    ):
        rows.append(_row(
            section="memory", row_id=row_id, label=label,
            claimed_field=field, claimed=claimed(field),
            measured=None, unit=(fields.get(field) or {}).get("unit"),
            compare="exact", evidence=None,
            boundary=_boundary(source_record=None), kind="cache",
            note="No measured cache-size probe in the repo record.",
        ))

    rows.append(_row(
        section="clocks", row_id="boost_clock",
        label="Max boost clock",
        claimed_field="boost_clock_mhz", claimed=claimed("boost_clock_mhz"),
        measured=None, unit="MHz", compare="relative",
        evidence=None, boundary=_boundary(source_record=None),
        kind="clock",
        note="No in-repo sustained CPU clock measurement.",
    ))
    rows.append(_row(
        section="power", row_id="tdp",
        label="Default TDP",
        claimed_field="default_tdp_w", claimed=claimed("default_tdp_w"),
        measured=None, unit="W", compare="relative",
        evidence=None, boundary=_boundary(source_record=None),
        kind="power",
        note="No in-repo package-power measurement.",
    ))
    rows.append(_row(
        section="graphics_media", row_id="igpu_clock",
        label="iGPU graphics frequency",
        claimed_field="igpu_clock_mhz", claimed=claimed("igpu_clock_mhz"),
        measured=None, unit="MHz", compare="relative",
        evidence=None, boundary=_boundary(source_record=None),
        kind="clock",
        note="Placeholder: iGPU media/clock measurement is filled by later phases. "
             "power_state_hold_grades.json records the iGPU separately as "
             "AMD Radeon(TM) Graphics.",
    ))
    grades, gdev = grades_for(root, "Radeon(TM) Graphics")
    if gdev:
        sustained = (gdev.get("sustained") or {}).get("core_mhz")
        rows[-1]["measured"] = sustained
        rows[-1]["evidence"] = "power_state_hold_grades.json"
        rows[-1]["boundary"] = _boundary(
            device=gdev.get("device"),
            date=grades.get("date"),
            source_record="power_state_hold_grades.json")
        rows[-1]["verdict"] = grade(
            claimed("igpu_clock_mhz"), sustained, compare="relative")
        rows[-1]["note"] = (
            "iGPU sustained core clock from power_state_hold_grades.json. "
            "Media codec rows are filled from Phase 6 probe records when present."
        )

    for field, label in (
        ("codec_h264_decode", "H.264 decode"),
        ("codec_av1_decode", "AV1 decode"),
    ):
        rows.append(_row(
            section="graphics_media", row_id=field, label=label,
            claimed_field=field, claimed=claimed(field),
            measured=None, unit=None, compare="presence",
            evidence=None, boundary=_boundary(source_record=None),
            kind="codec",
            note="Placeholder: media measurement is filled by later phases.",
        ))
    return rows, None


AI_BOX_SKUS = frozenset({"strix-halo", "dgx-spark", "apple-m4-max"})


def build_rows_ai_box(root, spec):
    """Claimed AI-box fields with no live measurements. All UNVERIFIED."""
    rows = []
    for name, field in (spec.get("fields") or {}).items():
        claimed = field.get("value")
        unit = field.get("unit")
        section = "memory" if "memory" in name or "bandwidth" in name else (
            "power" if "tdp" in name or "power" in name or "draw" in name else (
                "clocks" if "clock" in name or "frequency" in name else "compute"))
        rows.append(_row(
            section=section, row_id=name, label=name.replace("_", " "),
            claimed_field=name, claimed=claimed,
            measured=None, unit=unit, compare="relative",
            evidence=None, boundary=_boundary(source_record=spec.get("_file")),
            kind="claim",
            note=field.get("note") or (
                "No live AI-box measurement. Left UNVERIFIED."),
        ))
    return rows, None


def attach_detect(report, fixtures=None):
    try:
        detected = detect_all(fixtures=fixtures)
    except Exception as exc:  # pragma: no cover - defensive
        report["detect"] = {"status": "wall", "reason": str(exc)}
        return report
    report["detect"] = {
        "fixture": detected.get("fixture"),
        "devices": [
            {
                "name": d.get("name"),
                "arch": d.get("arch"),
                "adapter": d.get("adapter"),
                "id": d.get("id"),
            }
            for d in detected.get("devices") or []
        ],
    }
    return report


def build_report(device, *, root=None, fixtures=None):
    root = Path(root) if root else repo_root()
    spec = resolve_sku(device, root)
    problems = validate_spec(spec)
    if problems:
        raise ValueError("spec validation failed: " + "; ".join(problems))
    profile = load_profile(root, spec["profile"]) if spec.get("profile") else None
    sku_id = spec["sku_id"]
    if sku_id == "rx-9070-xt":
        rows, extra = build_rows_gfx1201(root, spec, profile)
    elif sku_id == "rx-5700-xt":
        rows, extra = build_rows_gfx1010(root, spec, profile)
    elif sku_id == "ryzen-9-9900x3d":
        rows, extra = build_rows_cpu(root, spec, profile)
    elif sku_id in ("strix-halo", "dgx-spark", "apple-m4-max"):
        rows, extra = build_rows_ai_box(root, spec)
    else:
        raise KeyError(sku_id)

    def _grade_graphics_row(raw):
        built = _row(
            section=raw.get("section") or "graphics_media",
            row_id=raw["id"],
            label=raw["label"],
            claimed_field=raw.get("claimed_field"),
            claimed=raw.get("claimed"),
            measured=raw.get("measured"),
            unit=raw.get("unit"),
            compare=raw.get("compare") or "presence",
            evidence=raw.get("evidence"),
            boundary=raw.get("boundary") or _boundary(source_record=None),
            kind=raw.get("kind") or "gpu_probe",
            note=raw.get("note"),
            hold=bool(raw.get("hold")),
        )
        return built

    rows = gpu_probes.apply_report_card_rows(
        rows, spec, root=root, grade_row=_grade_graphics_row)

    gaps = exposure_gaps.build_gaps(device, root=root)
    rows = [r for r in rows if r.get("section") != "exposure_gaps"]
    for gap_row in exposure_gaps.report_card_rows(gaps):
        built = _row(
            section="exposure_gaps",
            row_id=gap_row["id"],
            label=gap_row["label"],
            claimed_field=None,
            claimed=gap_row.get("claimed"),
            measured=gap_row.get("measured"),
            unit=None,
            compare="presence",
            evidence=gap_row.get("evidence"),
            boundary=gap_row.get("boundary") or _boundary(source_record=None),
            kind="exposure",
            note=gap_row.get("note"),
            library_exposure=gap_row.get("library_exposure"),
        )
        built["rank"] = gap_row.get("rank")
        built["silicon"] = gap_row.get("silicon")
        built["compiler"] = gap_row.get("compiler")
        built["left_on_table"] = gap_row.get("left_on_table")
        built["upstream"] = gap_row.get("upstream")
        built["duplicate_search"] = gap_row.get("duplicate_search")
        note = built.get("note") or ""
        if "kernel_microbench" in note:
            built["measurement_class"] = "rig-measured"
            built["measured_label"] = "rig-measured"
            built["note"] = note + " rig-measured; not the chip ceiling."
            built["verdict"] = "UNVERIFIED"
        elif built.get("verdict") == "MISSES":
            built["verdict"] = "UNVERIFIED"
        if built.get("id") == "F-18669-fp16tt2048":
            built["verdict"] = "UNVERIFIED"
        rows.append(built)

    for row in rows:
        if not verdict_allowed(row["verdict"]):
            row["verdict"] = "UNVERIFIED"
        blob = json.dumps(row)
        if "BLOCKED" in blob:
            raise ValueError(f"BLOCKED leaked into row {row['id']}")
        if row.get("kind") == "library_gemm" and row.get("unit") in ("tok/s", "t/s"):
            raise ValueError("tok/s mixed into a compute row")

    platform_records = platform_probes.load_records(sku_id, root=root)
    platform_probes.attach_perf_per_watt(
        rows,
        power_by_format=platform_probes.power_map_from_records(platform_records),
    )

    lock = _read_json(root / "upstream.lock.json")
    sku_kind = "cpu" if sku_id == "ryzen-9-9900x3d" else "gpu"
    grades_path = root / "power_state_hold_grades.json"
    grades_note = ""
    if grades_path.is_file():
        grades_note = (_read_json(grades_path).get("note") or "")
    if "ADL PMLog" in grades_note:
        for row in rows:
            if row.get("evidence") != "power_state_hold_grades.json":
                continue
            boundary = row.setdefault("boundary", {})
            if not boundary.get("driver"):
                boundary["driver"] = "ADL PMLog (Windows record)"
    stale_ids = regress.expire_report_rows(rows, lock, sku_kind=sku_kind)
    current_stack = regress.stack_from_lock(lock)

    report = {
        "sku": spec["sku"],
        "sku_id": sku_id,
        "arch": spec.get("arch"),
        "device_query": device,
        "spec_file": spec.get("_file"),
        "profile": spec.get("profile"),
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "tolerance": {
            "relative": REL_TOLERANCE,
            "rule": (
                "MATCH if |measured-claimed|/|claimed| <= 0.05; "
                "BEATS if measured > claimed*1.05; "
                "MISSES if measured < claimed*0.95; "
                "UNVERIFIED if claimed or measured or evidence is missing, "
                "units/kinds cannot be compared, or a hold note applies. "
                "Exact identity rows MATCH on equality. Missing data is "
                "UNVERIFIED."
            ),
        },
        "fields": spec["fields"],
        "rows": rows,
        "stack": current_stack,
        "clang_found": _found_clang(),
        "stale": {
            "count": len(stale_ids),
            "ids": stale_ids,
            "groups": _stale_groups(rows),
            "rule": (
                "A verdict is STALE when upstream.lock.json differs from "
                "the stack the verdict was measured on. Compared fields: "
                "ROCm, driver, clang, hipBLASLt tables hash, "
                "rocm-libraries commit, host kernel, host CPU. A field "
                "is compared only when both sides carry it. Driver "
                "strings drop a parenthetical suffix before comparison. "
                "A measured verdict with no recoverable stack pin is STALE."
            ),
        },
        "sections": {name: [r for r in rows if r["section"] == name]
                     for name in SECTIONS},
        "gaps": {
            "sku_id": gaps.get("sku_id"),
            "rank_rule": gaps.get("rank_rule"),
            "mix_rule": gaps.get("mix_rule"),
            "compiler_pass_rule": gaps.get("compiler_pass_rule"),
            "rows": gaps.get("rows"),
        },
    }
    if extra:
        report["swmmac"] = {
            "library_exposure": extra.get("library_exposure"),
            "compiler_note": extra.get("compiler_note"),
            "why_log": extra.get("why_log"),
            "campaign_log": extra.get("campaign_log"),
            "profile": extra.get("profile"),
            "roster_in_repo": extra.get("roster_in_repo"),
        }
    attach_detect(report, fixtures=fixtures)
    report["platform"] = platform_probes.platform_section(spec, root=root)
    report["unit_variation"] = unit_variation.variation_section(spec, root=root)
    report["across_units"] = unit_variation.across_units_section(spec, root=root)
    report["question_coverage"] = questions_report.report_card_section(spec)
    report["dtype_matrix"] = dtype_matrix_report.report_card_section(spec)
    report["ai_boxes"] = ai_boxes_report.report_card_section(spec)
    imported = imported_section(spec)
    if imported:
        report["imported"] = imported
    if sku_id == "ryzen-9-9900x3d":
        import cpu_probe
        report["cpu_probes"] = cpu_probe.report_card_cpu_probes(root)
    if is_private():
        report = redact_obj(report, private=True)
    return report


def _evidence_link(path, html_mode=False, prefix=""):
    if not path:
        return "—"
    href = path if str(path).startswith(("http://", "https://")) else prefix + path
    if html_mode:
        return f'<a href="{html.escape(href)}">{html.escape(path)}</a>'
    return f"[`{path}`]({href})"


def _found_clang():
    """Return the clang version string found on this machine, if any."""
    import shutil
    import subprocess
    for cmd in ("clang", "amdclang", "/opt/rocm/llvm/bin/clang"):
        path = cmd if cmd.startswith("/") else shutil.which(cmd)
        if not path:
            continue
        try:
            proc = subprocess.run(
                [path, "--version"], capture_output=True, text=True, timeout=15)
        except (OSError, subprocess.TimeoutExpired):
            continue
        text = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        if text:
            return text.splitlines()[0][:120]
    return None


def _stale_groups(rows):
    """Group stale verdicts by the lockfile fields that changed."""
    groups = {}
    for row in rows:
        if not row.get("stale"):
            continue
        diffs = row.get("stale_diffs") or []
        if not diffs:
            key = row.get("stale_reason") or "no stack pin"
            groups.setdefault(key, {"fields": [], "ids": [], "reason": key})
            groups[key]["ids"].append(row.get("id"))
            continue
        key = tuple(
            (d.get("field"), d.get("measured"), d.get("current"))
            for d in diffs
        )
        slot = groups.setdefault(key, {"fields": [], "ids": []})
        if not slot["fields"]:
            slot["fields"] = [
                {
                    "field": d.get("field"),
                    "old": d.get("measured"),
                    "new": d.get("current"),
                }
                for d in diffs
            ]
        slot["ids"].append(row.get("id"))
    return list(groups.values())


def _stale_group_lines(report):
    lines = []
    for group in (report.get("stale") or {}).get("groups") or []:
        ids = ", ".join(str(i) for i in group.get("ids") or [])
        if group.get("fields"):
            bits = [
                f"{item['field']} {item['old']} -> {item['new']}"
                for item in group["fields"]
            ]
            lines.append(f"- {'; '.join(bits)} ({ids})")
        else:
            lines.append(f"- {group.get('reason')} ({ids})")
    return lines


def render_markdown(report, *, link_prefix=""):
    lines = [
        f"# Silicon report card — {report['sku']}",
        "",
        f"- Device query: `{report['device_query']}`",
        f"- Arch: `{report.get('arch')}`",
        f"- Spec file: `{report.get('spec_file')}`",
        f"- Profile: `{report.get('profile')}`",
        f"- Generated: {report.get('generated')}",
        f"- Stack: ROCm {(report.get('stack') or {}).get('rocm')}; "
        f"driver={(report.get('stack') or {}).get('driver')}; "
        f"clang pin={(report.get('stack') or {}).get('clang')}; "
        f"clang found={report.get('clang_found') or 'unknown'}",
        f"- Stale verdicts: {(report.get('stale') or {}).get('count', 0)}",
        "",
        "## Tolerance rule",
        "",
        report["tolerance"]["rule"],
        "",
        "Claimed values come only from `specs/` records with a URL and a "
        "claims string. A missing measurement is UNVERIFIED, never a guess.",
        "",
        (report.get("stale") or {}).get("rule")
        or "A verdict is STALE when upstream.lock.json differs from the "
           "stack the verdict was measured on.",
        "",
    ]
    stale_lines = _stale_group_lines(report)
    if stale_lines:
        lines.append("Stale field changes:")
        lines.append("")
        lines.extend(stale_lines)
        lines.append("")
    detect = report.get("detect") or {}
    if detect.get("devices"):
        src = "fixture" if detect.get("fixture") else "live adapters"
        lines.append(f"Adapter listing ({src}):")
        for dev in detect["devices"]:
            name = dev.get("name")
            if name in (None, "", "None"):
                reason = dev.get("name_unknown_reason") or (
                    "adapter did not report a device name")
                name = f"unknown ({reason})"
            lines.append(
                f"- {dev.get('adapter')}: {name} "
                f"{dev.get('arch') or ''}".rstrip())
        lines.append("")

    fields = report.get("fields") or {}
    for section in SECTIONS:
        lines.append(f"## {SECTION_TITLES[section]}")
        lines.append("")
        if section == "graphics_media":
            lines.append(gpu_probes.GRAPHICS_MEDIA_INTRO)
            lines.append("")
        if section == "exposure_gaps":
            lines.append(
                "Fed from `anychip gaps` / `exposure_gaps.py`. Three levels "
                "per instruction family: silicon/ISA, compiler (device-pass "
                "`__has_builtin` / compile-and-emit), shipping library. "
                "Left-on-the-table is UNVERIFIED unless raw and library "
                "throughputs share kind and unit. Ranked by measured "
                "left-on-the-table ratio, then UNVERIFIED.")
            lines.append("")
            lines.append(
                "| Rank | Family | Silicon | Compiler | Library | "
                "Left on table | Verdict | Expiry | Evidence | Note |")
            lines.append("|---|---|---|---|---|---|---|---|---|---|")
            for row in report["sections"][section]:
                evidence = _evidence_link(row.get("evidence"), prefix=link_prefix)
                note = (row.get("note") or "").replace("|", "/")
                lot = row.get("left_on_table") or {}
                if lot.get("status") == "measured" and lot.get("ratio") is not None:
                    lot_s = f"{lot['ratio']:.4g}x"
                else:
                    lot_s = "UNVERIFIED"
                expiry = row.get("expiry") or "unmeasured"
                if row.get("stale"):
                    expiry = "STALE"
                lines.append(
                    f"| {row.get('rank') or ''} | {row['label']} | "
                    f"{row.get('silicon') or 'UNVERIFIED'} | "
                    f"{row.get('compiler') or 'UNVERIFIED'} | "
                    f"{row.get('library_exposure') or 'UNVERIFIED'} | "
                    f"{lot_s} | {row['verdict']} | {expiry} | {evidence} | {note} |")
            lines.append("")
            measured_rows = [r for r in report["sections"][section]
                             if r.get("measured") is not None]
            if measured_rows:
                lines.append("Boundary fields for measured cells:")
                lines.append("")
                for row in measured_rows:
                    b = row.get("boundary") or {}
                    lines.append(
                        f"- `{row['id']}`: device={b.get('device')}; "
                        f"driver={b.get('driver')}; rocm={b.get('rocm')}; "
                        f"clang={b.get('clang')}; shape={b.get('shape')}; "
                        f"date={b.get('date')}; source={b.get('source_record') or row.get('evidence')}"
                    )
                lines.append("")
            continue
        if section == "compute":
            lines.append(
                "| Row | Claimed | Measured | Perf/W | Verdict | Expiry | "
                "Evidence | Note |")
            lines.append("|---|---|---|---|---|---|---|---|")
        else:
            lines.append(
                "| Row | Claimed | Measured | Verdict | Expiry | Evidence | Note |")
            lines.append("|---|---|---|---|---|---|---|")
        for row in report["sections"][section]:
            field = fields.get(row.get("claimed_field")) if row.get("claimed_field") else None
            if field:
                claimed = _claimed_display(field)
            elif row.get("claimed") is not None:
                claimed = str(row["claimed"])
            else:
                claimed = "null"
            measured = _measured_display(row)
            evidence = _evidence_link(row.get("evidence"), prefix=link_prefix)
            note = (row.get("note") or "").replace("|", "/")
            if row.get("library_exposure"):
                note = (note + " " if note else "") + (
                    f"library exposure {row['library_exposure']}")
            expiry = row.get("expiry") or "unmeasured"
            if row.get("stale"):
                expiry = "STALE"
            if section == "compute":
                perf = row.get("perf_per_watt")
                perf_s = "UNVERIFIED" if perf is None else str(perf)
                lines.append(
                    f"| {row['label']} | {claimed} | {measured} | {perf_s} | "
                    f"{row['verdict']} | {expiry} | {evidence} | {note} |")
            else:
                lines.append(
                    f"| {row['label']} | {claimed} | {measured} | "
                    f"{row['verdict']} | {expiry} | {evidence} | {note} |")
        lines.append("")
        # Boundary dump for measured rows
        measured_rows = [r for r in report["sections"][section]
                         if r.get("measured") is not None]
        if measured_rows:
            lines.append("Boundary fields for measured cells:")
            lines.append("")
            for row in measured_rows:
                b = row.get("boundary") or {}
                lines.append(
                    f"- `{row['id']}`: device={b.get('device')}; "
                    f"driver={b.get('driver')}; rocm={b.get('rocm')}; "
                    f"clang={b.get('clang')}; shape={b.get('shape')}; "
                    f"date={b.get('date')}; source={b.get('source_record') or row.get('evidence')}"
                )
            lines.append("")
    platform = report.get("platform")
    if platform:
        lines.extend(_render_platform_md(platform, link_prefix=link_prefix))
    variation = report.get("unit_variation")
    if variation:
        lines.extend(_render_variation_md(variation, link_prefix=link_prefix))
    across = report.get("across_units")
    if across:
        lines.extend(_render_across_md(across, link_prefix=link_prefix))
    coverage = report.get("question_coverage")
    if coverage:
        lines.extend(questions_report.render_coverage_markdown(coverage))
    dtype_matrix = report.get("dtype_matrix")
    if dtype_matrix:
        lines.extend(dtype_matrix_report.render_markdown(dtype_matrix))
    ai_boxes = report.get("ai_boxes")
    if ai_boxes and ai_boxes.get("families"):
        lines.extend(ai_boxes_report.render_markdown(ai_boxes))
    imported = report.get("imported")
    if imported:
        lines.extend(_render_imported_md(imported, link_prefix=link_prefix))
    cpu_probes = report.get("cpu_probes")
    if cpu_probes:
        lines.extend(_render_cpu_probes_md(cpu_probes, link_prefix=link_prefix))
    return "\n".join(lines).rstrip() + "\n"


def _render_platform_md(section, *, link_prefix=""):
    lines = [
        f"## {section.get('title') or 'Platform'}",
        "",
        section.get("intro") or (
            "Fed from Phase 8 platform probe records. Rows with no live "
            "measurement are UNVERIFIED."),
        "",
        "| Row | Measured | Verdict | Evidence | Note |",
        "|---|---|---|---|---|",
    ]
    for row in section.get("rows") or []:
        evidence = _evidence_link(row.get("evidence"), prefix=link_prefix)
        measured = row.get("measured")
        if measured is None:
            measured_s = "—"
        else:
            unit = row.get("unit") or ""
            measured_s = f"{measured} {unit}".strip()
        note = (row.get("note") or "").replace("|", "/")
        lines.append(
            f"| {row.get('label')} | {measured_s} | "
            f"{row.get('verdict') or 'UNVERIFIED'} | {evidence} | {note} |")
    lines.append("")
    return lines


def _render_variation_md(section, *, link_prefix=""):
    lines = [
        f"## {section.get('title') or 'Unit variation'}",
        "",
        section.get("intro") or (
            "Fed from Phase 9 sample records and the read-only "
            "enabled-unit census. Rows with no live measurement are "
            "UNVERIFIED."),
        "",
        "| Row | Measured | Verdict | Evidence | Note |",
        "|---|---|---|---|---|",
    ]
    for row in section.get("rows") or []:
        evidence = _evidence_link(row.get("evidence"), prefix=link_prefix)
        measured = row.get("measured")
        if measured is None:
            measured_s = "—"
        else:
            unit = row.get("unit") or ""
            measured_s = f"{measured} {unit}".strip()
        note = (row.get("note") or "").replace("|", "/")
        lines.append(
            f"| {row.get('label')} | {measured_s} | "
            f"{row.get('verdict') or 'UNVERIFIED'} | {evidence} | {note} |")
    lines.append("")
    return lines


def _render_across_md(section, *, link_prefix=""):
    lines = [
        f"## {section.get('title') or 'Across units'}",
        "",
        section.get("intro") or (
            "Across-units comparison. n=1 stays UNVERIFIED."),
        "",
        "| Row | Measured | Verdict | Evidence | Note |",
        "|---|---|---|---|---|",
    ]
    for row in section.get("rows") or []:
        evidence = _evidence_link(row.get("evidence"), prefix=link_prefix)
        measured = row.get("measured")
        if measured is None:
            measured_s = "—"
        else:
            unit = row.get("unit") or ""
            measured_s = f"{measured} {unit}".strip()
        note = (row.get("note") or "").replace("|", "/")
        lines.append(
            f"| {row.get('label')} | {measured_s} | "
            f"{row.get('verdict') or 'UNVERIFIED'} | {evidence} | {note} |")
    lines.append("")
    return lines


def _render_imported_md(section, *, link_prefix=""):
    lines = [
        f"## {section.get('title') or 'Imported submission'}",
        "",
        section.get("intro") or (
            "Fed from `anychip import`. Hashes and the Ed25519 signature "
            "are re-checked on load."),
        "",
        "| Row | Measured | Verdict | Evidence | Note |",
        "|---|---|---|---|---|",
    ]
    for row in section.get("rows") or []:
        evidence = _evidence_link(row.get("evidence"), prefix=link_prefix)
        measured = row.get("measured")
        measured_s = "—" if measured is None else str(measured)
        note = (row.get("note") or "").replace("|", "/")
        lines.append(
            f"| {row.get('label')} | {measured_s} | "
            f"{row.get('verdict') or 'UNVERIFIED'} | {evidence} | {note} |")
    lines.append("")
    return lines


def _render_cpu_probes_md(section, *, link_prefix=""):
    lines = [
        f"## {section.get('title') or 'CPU probes / CCD comparison'}",
        "",
        "V-Cache CCD versus standard CCD. Live 9900X3D measurements are "
        "the owner's step. Fixture files are labelled FIXTURE DATA and "
        "are not 9900X3D measurements. Rows without live data are UNVERIFIED.",
        "",
        "| CCD | Role | L3 | Pointer-chase | Copy bandwidth | Verdict |",
        "|---|---|---|---|---|---|",
    ]
    cmp_ = section.get("ccd_comparison") or {}
    for role, key in (("V-Cache CCD", "vcache_ccd"),
                      ("standard CCD", "standard_ccd")):
        ccd = cmp_.get(key) or {}
        chase = ccd.get("pointer_chase_ns") or {}
        chase_s = ", ".join(f"{k} B: {v} ns" for k, v in chase.items()) or "—"
        bw = ccd.get("copy_gbs")
        bw_s = f"{bw} GB/s" if bw is not None else "—"
        l3 = ccd.get("l3_kb")
        l3_s = f"{l3} KB" if l3 is not None else "—"
        verdict = "UNVERIFIED" if not chase and bw is None else (
            "UNVERIFIED" if not section.get("live") else "UNVERIFIED")
        if section.get("live") and (chase or bw is not None):
            verdict = "UNVERIFIED"
        lines.append(
            f"| {ccd.get('id') or '—'} | {role} | {l3_s} | {chase_s} | "
            f"{bw_s} | {verdict} |")
    lines.append("")
    hint = section.get("scheduler_hint") or {}
    lines.append(
        f"OS scheduler hint: games={hint.get('games')}; "
        f"AI={hint.get('ai')}; status={hint.get('status')}. "
        f"{hint.get('note') or ''}".rstrip())
    lines.append("")
    errata = section.get("errata") or {}
    lines.append(
        f"Errata: {errata.get('status') or 'UNVERIFIED'}. "
        f"{errata.get('note') or ''}".rstrip())
    lines.append("")
    lines.append("| Probe family | Measured | Verdict | Evidence | Note |")
    lines.append("|---|---|---|---|---|")
    for row in section.get("rows") or []:
        evidence = _evidence_link(row.get("evidence"), prefix=link_prefix)
        measured = row.get("measured") if row.get("measured") is not None else "—"
        note = (row.get("note") or "").replace("|", "/")
        lines.append(
            f"| {row.get('label')} | {measured} | {row.get('verdict')} | "
            f"{evidence} | {note} |")
    lines.append("")
    return lines


def render_html(report, *, link_prefix=""):
    def esc(value):
        return html.escape("" if value is None else str(value))

    parts = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        f"<title>Silicon report card — {esc(report['sku'])}</title>",
        "<style>",
        "body{font-family:sans-serif;margin:2rem;line-height:1.4;}",
        "table{border-collapse:collapse;width:100%;margin:1rem 0;}",
        "th,td{border:1px solid #ccc;padding:.4rem .5rem;text-align:left;vertical-align:top;}",
        "th{background:#f4f4f4;}",
        ".MATCH{color:#0a7a28;font-weight:700;}",
        ".BEATS{color:#0b5cad;font-weight:700;}",
        ".MISSES{color:#a32020;font-weight:700;}",
        ".UNVERIFIED{color:#7a5b00;font-weight:700;}",
        ".STALE{color:#8a3b00;font-weight:700;}",
        "</style></head><body>",
        f"<h1>Silicon report card — {esc(report['sku'])}</h1>",
        "<ul>",
        f"<li>Device query: <code>{esc(report['device_query'])}</code></li>",
        f"<li>Arch: <code>{esc(report.get('arch'))}</code></li>",
        f"<li>Spec file: <code>{esc(report.get('spec_file'))}</code></li>",
        f"<li>Profile: <code>{esc(report.get('profile'))}</code></li>",
        f"<li>Generated: {esc(report.get('generated'))}</li>",
        f"<li>Stack: ROCm {esc((report.get('stack') or {}).get('rocm'))}; "
        f"driver={esc((report.get('stack') or {}).get('driver'))}; "
        f"clang pin={esc((report.get('stack') or {}).get('clang'))}; "
        f"clang found={esc(report.get('clang_found') or 'unknown')}</li>",
        f"<li>Stale verdicts: {esc((report.get('stale') or {}).get('count', 0))}</li>",
        "</ul>",
        "<h2>Tolerance rule</h2>",
        f"<p>{esc(report['tolerance']['rule'])}</p>",
        "<p>Claimed values come only from specs records with a URL and a "
        "claims string. A missing measurement is UNVERIFIED, never a guess.</p>",
        f"<p>{esc((report.get('stale') or {}).get('rule') or '')}</p>",
    ]
    fields = report.get("fields") or {}
    for section in SECTIONS:
        parts.append(f"<h2>{esc(SECTION_TITLES[section])}</h2>")
        if section == "graphics_media":
            parts.append(f"<p>{html.escape(gpu_probes.GRAPHICS_MEDIA_INTRO)}</p>")
        if section == "exposure_gaps":
            parts.append(
                "<p>Fed from the exposure-gap census. Three levels per "
                "instruction family: silicon/ISA, compiler (device-pass "
                "<code>__has_builtin</code> / compile-and-emit), shipping "
                "library. Left-on-the-table is UNVERIFIED unless raw and "
                "library throughputs share kind and unit.</p>")
            parts.append(
                "<table><thead><tr><th>Rank</th><th>Family</th><th>Silicon</th>"
                "<th>Compiler</th><th>Library</th><th>Left on table</th>"
                "<th>Verdict</th><th>Expiry</th><th>Evidence</th><th>Note</th></tr></thead><tbody>")
            for row in report["sections"][section]:
                note = row.get("note") or ""
                lot = row.get("left_on_table") or {}
                if lot.get("status") == "measured" and lot.get("ratio") is not None:
                    lot_s = f"{lot['ratio']:.4g}x"
                else:
                    lot_s = "UNVERIFIED"
                expiry = "STALE" if row.get("stale") else (row.get("expiry") or "unmeasured")
                parts.append(
                    "<tr>"
                    f"<td>{esc(row.get('rank'))}</td>"
                    f"<td>{esc(row['label'])}</td>"
                    f"<td>{esc(row.get('silicon') or 'UNVERIFIED')}</td>"
                    f"<td>{esc(row.get('compiler') or 'UNVERIFIED')}</td>"
                    f"<td>{esc(row.get('library_exposure') or 'UNVERIFIED')}</td>"
                    f"<td>{esc(lot_s)}</td>"
                    f"<td class='{esc(row['verdict'])}'>{esc(row['verdict'])}</td>"
                    f"<td class='{esc(expiry)}'>{esc(expiry)}</td>"
                    f"<td>{_evidence_link(row.get('evidence'), html_mode=True, prefix=link_prefix)}</td>"
                    f"<td>{esc(note)}</td>"
                    "</tr>")
            parts.append("</tbody></table>")
            continue
        if section == "compute":
            parts.append(
                "<table><thead><tr><th>Row</th><th>Claimed</th><th>Measured</th>"
                "<th>Perf/W</th><th>Verdict</th><th>Expiry</th><th>Evidence</th>"
                "<th>Note</th></tr></thead><tbody>")
        else:
            parts.append(
                "<table><thead><tr><th>Row</th><th>Claimed</th><th>Measured</th>"
                "<th>Verdict</th><th>Expiry</th><th>Evidence</th><th>Note</th></tr></thead><tbody>")
        for row in report["sections"][section]:
            field = fields.get(row.get("claimed_field")) if row.get("claimed_field") else None
            if field:
                claimed = _claimed_display(field)
            elif row.get("claimed") is not None:
                claimed = str(row["claimed"])
            else:
                claimed = "null"
            note = row.get("note") or ""
            if row.get("library_exposure"):
                note = (note + " " if note else "") + (
                    f"library exposure {row['library_exposure']}")
            expiry = "STALE" if row.get("stale") else (row.get("expiry") or "unmeasured")
            if section == "compute":
                perf = row.get("perf_per_watt")
                perf_s = "UNVERIFIED" if perf is None else str(perf)
                parts.append(
                    "<tr>"
                    f"<td>{esc(row['label'])}</td>"
                    f"<td>{esc(claimed)}</td>"
                    f"<td>{esc(_measured_display(row))}</td>"
                    f"<td class='UNVERIFIED'>{esc(perf_s)}</td>"
                    f"<td class='{esc(row['verdict'])}'>{esc(row['verdict'])}</td>"
                    f"<td class='{esc(expiry)}'>{esc(expiry)}</td>"
                    f"<td>{_evidence_link(row.get('evidence'), html_mode=True, prefix=link_prefix)}</td>"
                    f"<td>{esc(note)}</td>"
                    "</tr>")
            else:
                parts.append(
                    "<tr>"
                    f"<td>{esc(row['label'])}</td>"
                    f"<td>{esc(claimed)}</td>"
                    f"<td>{esc(_measured_display(row))}</td>"
                    f"<td class='{esc(row['verdict'])}'>{esc(row['verdict'])}</td>"
                    f"<td class='{esc(expiry)}'>{esc(expiry)}</td>"
                    f"<td>{_evidence_link(row.get('evidence'), html_mode=True, prefix=link_prefix)}</td>"
                    f"<td>{esc(note)}</td>"
                    "</tr>")
        parts.append("</tbody></table>")
    platform = report.get("platform")
    if platform:
        parts.extend(_render_platform_html(platform, link_prefix=link_prefix))
    variation = report.get("unit_variation")
    if variation:
        parts.extend(_render_variation_html(variation, link_prefix=link_prefix))
    across = report.get("across_units")
    if across:
        parts.extend(_render_across_html(across, link_prefix=link_prefix))
    coverage = report.get("question_coverage")
    if coverage:
        parts.extend(_render_question_coverage_html(coverage, link_prefix=link_prefix))
    dtype_matrix = report.get("dtype_matrix")
    if dtype_matrix:
        parts.extend(dtype_matrix_report.render_html(dtype_matrix))
    ai_boxes = report.get("ai_boxes")
    if ai_boxes and ai_boxes.get("families"):
        parts.extend(ai_boxes_report.render_html(ai_boxes))
    imported = report.get("imported")
    if imported:
        parts.extend(_render_imported_html(imported, link_prefix=link_prefix))
    cpu_probes = report.get("cpu_probes")
    if cpu_probes:
        parts.extend(_render_cpu_probes_html(cpu_probes, link_prefix=link_prefix))
    parts.append("</body></html>")
    return "\n".join(parts) + "\n"


def _render_platform_html(section, *, link_prefix=""):
    def esc(value):
        return html.escape("" if value is None else str(value))

    parts = [
        f"<h2>{esc(section.get('title') or 'Platform')}</h2>",
        f"<p>{esc(section.get('intro') or '')}</p>",
        "<table><thead><tr><th>Row</th><th>Measured</th><th>Verdict</th>"
        "<th>Evidence</th><th>Note</th></tr></thead><tbody>",
    ]
    for row in section.get("rows") or []:
        measured = row.get("measured")
        if measured is None:
            measured_s = "—"
        else:
            unit = row.get("unit") or ""
            measured_s = f"{measured} {unit}".strip()
        parts.append(
            "<tr>"
            f"<td>{esc(row.get('label'))}</td>"
            f"<td>{esc(measured_s)}</td>"
            f"<td class='UNVERIFIED'>{esc(row.get('verdict') or 'UNVERIFIED')}</td>"
            f"<td>{_evidence_link(row.get('evidence'), html_mode=True, prefix=link_prefix)}</td>"
            f"<td>{esc(row.get('note') or '')}</td>"
            "</tr>")
    parts.append("</tbody></table>")
    return parts


def _render_variation_html(section, *, link_prefix=""):
    def esc(value):
        return html.escape("" if value is None else str(value))

    parts = [
        f"<h2>{esc(section.get('title') or 'Unit variation')}</h2>",
        f"<p>{esc(section.get('intro') or '')}</p>",
        "<table><thead><tr><th>Row</th><th>Measured</th><th>Verdict</th>"
        "<th>Evidence</th><th>Note</th></tr></thead><tbody>",
    ]
    for row in section.get("rows") or []:
        measured = row.get("measured")
        if measured is None:
            measured_s = "—"
        else:
            unit = row.get("unit") or ""
            measured_s = f"{measured} {unit}".strip()
        parts.append(
            "<tr>"
            f"<td>{esc(row.get('label'))}</td>"
            f"<td>{esc(measured_s)}</td>"
            f"<td class='UNVERIFIED'>{esc(row.get('verdict') or 'UNVERIFIED')}</td>"
            f"<td>{_evidence_link(row.get('evidence'), html_mode=True, prefix=link_prefix)}</td>"
            f"<td>{esc(row.get('note') or '')}</td>"
            "</tr>")
    parts.append("</tbody></table>")
    return parts


def _render_across_html(section, *, link_prefix=""):
    def esc(value):
        return html.escape("" if value is None else str(value))

    parts = [
        f"<h2>{esc(section.get('title') or 'Across units')}</h2>",
        f"<p>{esc(section.get('intro') or '')}</p>",
        "<table><thead><tr><th>Row</th><th>Measured</th><th>Verdict</th>"
        "<th>Evidence</th><th>Note</th></tr></thead><tbody>",
    ]
    for row in section.get("rows") or []:
        measured = row.get("measured")
        if measured is None:
            measured_s = "—"
        else:
            unit = row.get("unit") or ""
            measured_s = f"{measured} {unit}".strip()
        parts.append(
            "<tr>"
            f"<td>{esc(row.get('label'))}</td>"
            f"<td>{esc(measured_s)}</td>"
            f"<td class='UNVERIFIED'>{esc(row.get('verdict') or 'UNVERIFIED')}</td>"
            f"<td>{_evidence_link(row.get('evidence'), html_mode=True, prefix=link_prefix)}</td>"
            f"<td>{esc(row.get('note') or '')}</td>"
            "</tr>")
    parts.append("</tbody></table>")
    return parts


def _render_question_coverage_html(section, *, link_prefix=""):
    def esc(value):
        return html.escape("" if value is None else str(value))

    parts = [
        f"<h2>{esc(section.get('title') or 'Question coverage')}</h2>",
        f"<p>{esc(section.get('intro') or '')}</p>",
    ]
    if section.get("fixture") or section.get("label"):
        parts.append(
            "<p>Catalog source: fixture question text "
            "(committed catalog files are absent). Not a measurement.</p>"
        )
    parts.append(
        "<p>Asked "
        f"{esc(section.get('asked'))} / answered {esc(section.get('answered'))} / "
        f"wall {esc(section.get('wall'))}. Verdict: "
        f"{esc(section.get('verdict') or 'UNVERIFIED')}.</p>"
    )
    parts.append(
        "<table><thead><tr><th>Format</th><th>Asked</th><th>Answered</th>"
        "<th>Wall</th><th>Verdict</th></tr></thead><tbody>"
    )
    for row in section.get("rows") or []:
        parts.append(
            "<tr>"
            f"<td>{esc(row.get('format'))}</td>"
            f"<td>{esc(row.get('asked'))}</td>"
            f"<td>{esc(row.get('answered'))}</td>"
            f"<td>{esc(row.get('wall'))}</td>"
            f"<td class='UNVERIFIED'>{esc(row.get('verdict') or 'UNVERIFIED')}</td>"
            "</tr>")
    parts.append("</tbody></table>")
    parts.append("<p>Walls are results.</p>")
    return parts


def _render_imported_html(section, *, link_prefix=""):
    def esc(value):
        return html.escape("" if value is None else str(value))

    parts = [
        f"<h2>{esc(section.get('title') or 'Imported submission')}</h2>",
        f"<p>{esc(section.get('intro') or '')}</p>",
        "<table><thead><tr><th>Row</th><th>Measured</th><th>Verdict</th>"
        "<th>Evidence</th><th>Note</th></tr></thead><tbody>",
    ]
    for row in section.get("rows") or []:
        measured = row.get("measured")
        measured_s = "—" if measured is None else str(measured)
        parts.append(
            "<tr>"
            f"<td>{esc(row.get('label'))}</td>"
            f"<td>{esc(measured_s)}</td>"
            f"<td class='{esc(row.get('verdict') or 'UNVERIFIED')}'>"
            f"{esc(row.get('verdict') or 'UNVERIFIED')}</td>"
            f"<td>{_evidence_link(row.get('evidence'), html_mode=True, prefix=link_prefix)}</td>"
            f"<td>{esc(row.get('note') or '')}</td>"
            "</tr>")
    parts.append("</tbody></table>")
    return parts


def _render_cpu_probes_html(section, *, link_prefix=""):
    def esc(value):
        return html.escape("" if value is None else str(value))

    parts = [
        f"<h2>{esc(section.get('title') or 'CPU probes / CCD comparison')}</h2>",
        "<p>V-Cache CCD versus standard CCD. Live 9900X3D measurements "
        "are the owner's step. Fixture files are labelled FIXTURE DATA "
        "and are not 9900X3D measurements. Rows without live data are "
        "UNVERIFIED.</p>",
        "<table><thead><tr><th>CCD</th><th>Role</th><th>L3</th>"
        "<th>Pointer-chase</th><th>Copy bandwidth</th><th>Verdict</th>"
        "</tr></thead><tbody>",
    ]
    cmp_ = section.get("ccd_comparison") or {}
    for role, key in (("V-Cache CCD", "vcache_ccd"),
                      ("standard CCD", "standard_ccd")):
        ccd = cmp_.get(key) or {}
        chase = ccd.get("pointer_chase_ns") or {}
        chase_s = ", ".join(f"{k} B: {v} ns" for k, v in chase.items()) or "—"
        bw = ccd.get("copy_gbs")
        bw_s = f"{bw} GB/s" if bw is not None else "—"
        l3 = ccd.get("l3_kb")
        l3_s = f"{l3} KB" if l3 is not None else "—"
        parts.append(
            "<tr>"
            f"<td>{esc(ccd.get('id') or '—')}</td>"
            f"<td>{esc(role)}</td>"
            f"<td>{esc(l3_s)}</td>"
            f"<td>{esc(chase_s)}</td>"
            f"<td>{esc(bw_s)}</td>"
            "<td class='UNVERIFIED'>UNVERIFIED</td>"
            "</tr>")
    parts.append("</tbody></table>")
    hint = section.get("scheduler_hint") or {}
    parts.append(
        f"<p>OS scheduler hint: games={esc(hint.get('games'))}; "
        f"AI={esc(hint.get('ai'))}; status={esc(hint.get('status'))}. "
        f"{esc(hint.get('note') or '')}</p>")
    errata = section.get("errata") or {}
    parts.append(
        f"<p>Errata: {esc(errata.get('status') or 'UNVERIFIED')}. "
        f"{esc(errata.get('note') or '')}</p>")
    parts.append(
        "<table><thead><tr><th>Probe family</th><th>Measured</th>"
        "<th>Verdict</th><th>Evidence</th><th>Note</th></tr></thead><tbody>")
    for row in section.get("rows") or []:
        measured = row.get("measured") if row.get("measured") is not None else "—"
        parts.append(
            "<tr>"
            f"<td>{esc(row.get('label'))}</td>"
            f"<td>{esc(measured)}</td>"
            f"<td class='UNVERIFIED'>{esc(row.get('verdict'))}</td>"
            f"<td>{_evidence_link(row.get('evidence'), html_mode=True, prefix=link_prefix)}</td>"
            f"<td>{esc(row.get('note') or '')}</td>"
            "</tr>")
    parts.append("</tbody></table>")
    return parts


def write_reports(report, out_dir, *, formats=("md", "html"), link_prefix="../"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = report["sku_id"]
    written = []
    if "md" in formats:
        path = out / f"{stem}.md"
        path.write_text(render_markdown(report, link_prefix=link_prefix),
                        encoding="utf-8")
        written.append(path)
    if "html" in formats:
        path = out / f"{stem}.html"
        path.write_text(render_html(report, link_prefix=link_prefix),
                        encoding="utf-8")
        written.append(path)
    return written


def parse_formats(value):
    if value in (None, "both"):
        return ("md", "html")
    if value in ("md", "markdown"):
        return ("md",)
    if value == "html":
        return ("html",)
    raise ValueError(f"unknown format {value!r}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="AnyChip silicon report card")
    ap.add_argument("device", nargs="?", default=None,
                    help="gfx1201, gfx1010, 9900x3d, or SKU slug")
    ap.add_argument("--system", action="store_true",
                    help="system summary plus one card per inventoried chip")
    ap.add_argument("--inventory-fixtures", default=None,
                    help="inventory fixture JSON labelled FIXTURE DATA")
    ap.add_argument("--format", default="both",
                    help="md, html, or both (default both)")
    ap.add_argument("--out", default=None,
                    help="write report files to this directory")
    ap.add_argument("--fixtures", default=None,
                    help="adapter fixture JSON (CI / no GPU)")
    ap.add_argument("--json", action="store_true",
                    help="print the report object as JSON")
    ap.add_argument("--private", action="store_true",
                    help="fully local; redact serials, hostnames, usernames")
    ap.add_argument("--imported", default=None,
                    help="verified Phase 10 import JSON for the report card")
    args = ap.parse_args(argv)
    if args.private:
        from trust.private import enable_private
        enable_private()
    if args.imported:
        import os
        os.environ["ANYCHIP_IMPORTED_BUNDLE"] = args.imported
    if args.system:
        from inventory.cards import write_cards
        from inventory.collect import collect_inventory
        inventory = collect_inventory(
            fixtures=args.inventory_fixtures or args.fixtures)
        out_dir = args.out or "reports/system"
        written = write_cards(inventory, out_dir)
        from questions.report import render_coverage_markdown, system_coverage
        coverage = system_coverage(inventory)
        sys_md = Path(out_dir) / "system.md"
        extra = "\n".join(render_coverage_markdown(coverage))
        if sys_md.is_file():
            text = sys_md.read_text(encoding="utf-8")
            if "Question coverage" not in text:
                sys_md.write_text(text.rstrip() + "\n\n" + extra, encoding="utf-8")
        from dtype_matrix.report import render_markdown as render_dtype_md
        from dtype_matrix.report import system_section as dtype_system
        dtype_sec = dtype_system(inventory)
        if sys_md.is_file():
            text = sys_md.read_text(encoding="utf-8")
            if "Phase 13 dtype-matrix" not in text:
                sys_md.write_text(
                    text.rstrip() + "\n\n" + "\n".join(render_dtype_md(dtype_sec)),
                    encoding="utf-8")
        from ai_boxes.report import render_markdown as render_aibox_md
        from ai_boxes.report import system_section as aibox_system
        aibox_sec = aibox_system(inventory)
        if sys_md.is_file() and aibox_sec.get("devices"):
            text = sys_md.read_text(encoding="utf-8")
            if "Phase 11 AI-box" not in text:
                sys_md.write_text(
                    text.rstrip() + "\n\n" + "\n".join(
                        render_aibox_md(aibox_sec)),
                    encoding="utf-8")
        if args.json:
            print(json.dumps(written["system"], indent=2, sort_keys=True,
                             default=str))
        else:
            print(f"wrote system cards under {out_dir}")
            for path in written["written"]:
                print(f"  {path}")
        return 0
    if not args.device:
        print("anychip report: device is required unless --system",
              file=sys.stderr)
        return 2
    try:
        formats = parse_formats(args.format)
        report = build_report(args.device, fixtures=args.fixtures)
    except KeyError as exc:
        print(f"anychip report: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"anychip report: {exc}", file=sys.stderr)
        return 2
    if args.out:
        write_reports(report, args.out, formats=formats)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, default=str))
    elif "md" in formats:
        sys.stdout.write(render_markdown(report))
    elif "html" in formats:
        sys.stdout.write(render_html(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
