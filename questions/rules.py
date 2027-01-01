"""Applicability, GEMM filter, and adaptation rules for the question battery.

GRID-RULES.md in the committed catalog wins when present. Until then
these rules are FIXTURE DATA: they encode the designed tag counts
(CORE 1430 / ROLE 250 / SCALEQ 103 / HOME 87 / FLOATSPEC 82 / BLOCK 48)
and a deterministic family mapping so the expander can run.
"""
from __future__ import annotations

TAGS = ("CORE", "ROLE", "SCALEQ", "HOME", "FLOATSPEC", "BLOCK")
DESIGNED_TAG_COUNTS = {
    "CORE": 1430,
    "ROLE": 250,
    "SCALEQ": 103,
    "HOME": 87,
    "FLOATSPEC": 82,
    "BLOCK": 48,
}
APPLICABILITY_MODES = ("as-is", "adapt", "format-only")

HOME_FORMATS = frozenset({"fp8_e4m3", "fp8_e5m2"})
ACCURACY_ONLY_KINDS = frozenset({"posit", "logarithmic"})
FLOAT_KINDS = frozenset({
    "float", "float-stochastic", "split-float", "accumulation-view",
})
INT_KINDS = frozenset({
    "int", "int-saturating", "int-modular", "ternary", "fixed-point",
})
BLOCK_KINDS = frozenset({"block-scaled", "block-float"})
METHOD_KINDS = frozenset({"method"})
COMPLEX_KINDS = frozenset({"complex"})
COMPOSITE_KINDS = frozenset({"composite", "accumulator", "sparsity"})

# Types that are not GEMM operands. The planned 7-family grid must not
# emit GEMM cells for these.
NON_GEMM_KINDS = frozenset({
    "power-behavior",
    "axis",
    "method",
    "role",
    "cooperation",
    "boolean-matrix",
})
GEMM_KINDS = frozenset({
    "float", "int", "complex", "composite", "block-scaled", "ternary",
    "split-float", "accumulation-view", "accumulator", "sparsity",
    "posit", "fixed-point", "logarithmic", "block-float",
    "int-saturating", "int-modular", "float-stochastic",
})

ACCURACY_FAMILIES = frozenset({
    "FMT", "ERR", "ACCUM", "EDGE", "CALIB", "DETERM", "INPUT", "MIXED",
})
NON_GEMM_FAMILIES = frozenset({
    "ENV", "STATE", "DETERM", "MULTI", "EMUL",
})

# Fixture tag assignment. Real GRID-RULES.md replaces this mapping.
FIXTURE_TAG_RULES = (
    ("ROLE", {"families": ("SERVE", "ATTN", "MOE")}),
    ("FLOATSPEC", {"families": ("FMT",), "limit": 82}),
    ("HOME", {"families": ("MULTI",)}),
    ("HOME", {"families": ("EMUL",), "limit": 27}),
    ("SCALEQ", {"families": ("SCALE",), "limit": 103}),
    ("BLOCK", {"families": ("SPARSE",), "limit": 48}),
)


def is_gemm_type(entry):
    kind = (entry or {}).get("kind")
    if kind in NON_GEMM_KINDS:
        return False
    if kind in GEMM_KINDS:
        return True
    return False


def format_profile(entry):
    """Classify one registry row for question expansion."""
    entry = entry or {}
    kind = entry.get("kind")
    name = entry.get("name")
    bits = entry.get("bits")
    domain = entry.get("domain")
    gemm = is_gemm_type(entry)
    accuracy_only = kind in ACCURACY_ONLY_KINDS
    float_like = kind in FLOAT_KINDS or kind in ("posit", "logarithmic")
    int_like = kind in INT_KINDS
    block_scaled = kind in BLOCK_KINDS
    method = kind in METHOD_KINDS
    numeric = gemm and kind not in ("sparsity",)
    return {
        "name": name,
        "kind": kind,
        "bits": bits,
        "domain": domain,
        "home": name in HOME_FORMATS,
        "gemm": gemm,
        "accuracy_only": accuracy_only,
        "float_like": float_like,
        "int_like": int_like,
        "block_scaled": block_scaled,
        "method": method,
        "numeric": numeric or method or kind in ("role", "axis"),
        "status": entry.get("status"),
    }


def assign_fixture_tags(rows):
    """Assign FIXTURE DATA tags that hit the designed counts.

    rows: iterable of dicts with id and family, catalog order.
    """
    assigned = {}
    remaining = []
    family_seen = {}
    for row in rows:
        family_seen.setdefault(row["family"], []).append(row["id"])
    used = set()
    for tag, spec in FIXTURE_TAG_RULES:
        ids = []
        for family in spec["families"]:
            ids.extend(family_seen.get(family) or [])
        limit = spec.get("limit")
        if limit is not None:
            ids = ids[:limit]
        for qid in ids:
            if qid in used:
                continue
            assigned[qid] = tag
            used.add(qid)
    for row in rows:
        if row["id"] not in assigned:
            assigned[row["id"]] = "CORE"
            remaining.append(row["id"])
    return assigned


def _mode_for_home(profile):
    return "as-is" if profile["home"] else "adapt"


def question_applies(question, profile):
    """Return (mode, note) or (None, reason) when the question is skipped."""
    tag = question.get("tag") or "CORE"
    family = question.get("family")
    name = profile["name"]
    kind = profile["kind"]

    if kind in ("power-behavior", "axis", "cooperation", "boolean-matrix"):
        if family in NON_GEMM_FAMILIES and tag == "CORE":
            return "adapt", (
                f"{name} is not a GEMM operand ({kind}); CORE {family} "
                f"question adapted to a device/axis probe, not a GEMM cell"
            )
        return None, f"{name} ({kind}) is not a numeric GEMM format"

    if profile["accuracy_only"]:
        if family not in ACCURACY_FAMILIES:
            return None, (
                f"{name} is accuracy-only ({kind}); {family} throughput/"
                f"serving legs are not asked"
            )
        if tag == "HOME":
            return None, f"HOME questions stay on the FP8 campaign formats"
        if tag == "FLOATSPEC" and not profile["float_like"]:
            return None, f"FLOATSPEC does not apply to {name}"
        if tag == "BLOCK" and not profile["block_scaled"]:
            return None, f"BLOCK questions need a block-scaled format"
        return "adapt", (
            f"{name} ({kind}) is graded accuracy-only; GEMM throughput "
            f"and picker legs are omitted"
        )

    if tag == "HOME":
        if profile["home"]:
            return "format-only", None
        return None, "HOME questions stay on the FP8 campaign formats"

    if tag == "FLOATSPEC":
        if not profile["float_like"] and kind not in COMPLEX_KINDS:
            return None, f"FLOATSPEC (NaN/Inf/subnormal) does not apply to {name}"
        if profile["home"]:
            return "as-is", None
        return "adapt", (
            f"FLOATSPEC rewritten for {name} specials, range, and "
            f"subnormal rules; FP8 E4M3/E5M2 encodings are not assumed"
        )

    if tag == "BLOCK":
        if profile["block_scaled"]:
            return "as-is" if profile["home"] else "adapt", (
                None if profile["home"] else
                f"BLOCK scale/block-size questions adapted to {name} "
                f"block anatomy"
            )
        if profile["method"]:
            return "adapt", (
                f"{name} is a quant method; BLOCK questions apply to its "
                f"group/block scales, not as a raw GEMM dtype"
            )
        return None, f"BLOCK questions need a block-scaled format or method"

    if tag == "SCALEQ":
        if profile["method"]:
            return "adapt", (
                f"SCALEQ adapted to {name} calibration/scale selection"
            )
        if not (profile["numeric"] or profile["block_scaled"] or profile["int_like"]
                or profile["float_like"] or kind in COMPLEX_KINDS | COMPOSITE_KINDS):
            return None, f"SCALEQ does not apply to {name}"
        if profile["home"]:
            return "as-is", None
        note = f"SCALEQ rewritten for {name} scale storage and amax rules"
        if profile["int_like"]:
            note = (
                f"SCALEQ rewritten for {name} integer scale/zero-point; "
                f"FP8 scale underflow rules are not assumed"
            )
        return "adapt", note

    if tag == "ROLE":
        if profile["method"] or kind == "role":
            return "adapt", (
                f"ROLE question adapted to {name} as a method/role, "
                f"not as an FP8 storage format"
            )
        if not profile["gemm"] and kind != "role":
            return None, f"ROLE does not apply to {name}"
        if profile["home"]:
            return "as-is", None
        return "adapt", (
            f"ROLE (weights/activations/KV/accum) rewritten for {name}"
        )

    # CORE
    if profile["method"]:
        return "adapt", (
            f"CORE question adapted to quant method {name}; "
            f"the artifact is graded method-vs-method at equal bits"
        )
    if kind == "role":
        return "adapt", f"CORE question adapted to KV/role type {name}"
    if not profile["gemm"]:
        return None, f"CORE GEMM question does not apply to {name}"
    if profile["home"]:
        return "as-is", None
    note = f"CORE question carried to {name}; format-specific constants rewritten"
    if profile["int_like"]:
        note = (
            f"CORE question adapted to integer format {name}; "
            f"FP8 NaN/Inf/subnormal premises do not apply"
        )
    elif profile["block_scaled"]:
        note = (
            f"CORE question adapted to block-scaled {name}; "
            f"element format and scale type both named in the rewrite"
        )
    elif kind in COMPLEX_KINDS:
        note = f"CORE question adapted to complex format {name} (component rules)"
    elif kind in COMPOSITE_KINDS:
        note = (
            f"CORE question adapted to composite/vector type {name}; "
            f"lane width comes from the registry anatomy"
        )
    return "adapt", note


def device_accepts_format(device, entry):
    """True when this device class should be asked about this format."""
    if not device:
        return True
    status = device.get("status")
    if status in ("disabled", "passthrough", "driver-missing"):
        return False
    klass = device.get("class")
    domain = (entry or {}).get("domain") or "both"
    if klass == "npu":
        return False
    if klass == "cpu":
        return domain in ("cpu", "both")
    if klass in ("igpu", "dgpu", "soc-unified", "gpu"):
        return domain in ("gpu", "both")
    return True
