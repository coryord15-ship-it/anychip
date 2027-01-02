"""Question executors.

A question is measured only when a device cell built for that question
actually ran. Format-spec answers are computed from the registry and are
not measurements.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

TAG_EXECUTORS = {
    "CORE": "core-gemm",
    "ROLE": "role-gemm",
    "SCALEQ": "scale-quant",
    "BLOCK": "block-scaled",
    "FLOATSPEC": "format-spec",
    "HOME": "home-format",
}

HERE = Path(__file__).resolve().parent
LAYOUT_RE = re.compile(r"\b(NN|TN|NT|TT)\b")
SHAPE_RE = re.compile(r"\b(\d+)\s*[xX×]\s*(\d+)\s*[xX×]\s*(\d+)\b")
CUBE_RE = re.compile(r"\b(\d+)\s*\^\s*3\b")
INPUT_WORDS = (
    ("nan", "nan-inf"),
    ("inf", "nan-inf"),
    ("denormal", "denormal"),
    ("subnormal", "denormal"),
    ("outlier", "outliers"),
    ("zero", "zeros"),
    ("ones", "ones"),
)


def executor_for(question):
    return TAG_EXECUTORS.get((question or {}).get("tag"))


def code_sha(name):
    blob = (HERE / "executors.py").read_bytes() + str(name or "").encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _registry_entry(fmt):
    import dtype_registry
    for entry in dtype_registry.load_registry()["types"]:
        if entry.get("name") == fmt:
            return entry
    return None


def format_code_census(fmt):
    """Count code classes from the format's own bit layout."""
    entry = _registry_entry(fmt)
    if not entry:
        return None
    anatomy = entry.get("anatomy") or {}
    bits = entry.get("bits")
    exp_bits = anatomy.get("exponent")
    mant_bits = anatomy.get("mantissa")
    if not bits or exp_bits is None or mant_bits is None:
        return None
    if int(bits) > 16:
        return None
    name = str(fmt)
    no_inf = name in ("fp8_e4m3",) or "fnuz" in name
    counts = {"normal": 0, "subnormal": 0, "zero": 0, "inf": 0, "nan": 0}
    exp_max = (1 << int(exp_bits)) - 1
    mant_max = (1 << int(mant_bits)) - 1
    for code in range(1 << int(bits)):
        mant = code & mant_max
        exp = (code >> int(mant_bits)) & exp_max
        if exp == 0 and mant == 0:
            counts["zero"] += 1
        elif exp == 0:
            counts["subnormal"] += 1
        elif exp == exp_max and no_inf and mant == mant_max:
            counts["nan"] += 1
        elif exp == exp_max and no_inf:
            counts["normal"] += 1
        elif exp == exp_max and mant == 0:
            counts["inf"] += 1
        elif exp == exp_max:
            counts["nan"] += 1
        else:
            counts["normal"] += 1
    counts["format"] = name
    counts["bits"] = int(bits)
    counts["finite"] = counts["normal"] + counts["subnormal"] + counts["zero"]
    return counts


def question_formats(question):
    applicability = (question or {}).get("applicability") or {}
    text = str((question or {}).get("text") or "").lower()
    named = [fmt for fmt in applicability if fmt.lower() in text or fmt.replace("_", "") in text]
    if named:
        return named
    return list(applicability)


def device_spec(question):
    """Return a per-question device cell, or None when the question does not name one."""
    text = str((question or {}).get("text") or "")
    formats = question_formats(question)
    if not formats:
        return None
    layout_match = LAYOUT_RE.search(text)
    shape_match = SHAPE_RE.search(text)
    cube_match = CUBE_RE.search(text)
    inputs = None
    lowered = text.lower()
    for word, name in INPUT_WORDS:
        if word in lowered:
            inputs = name
            break
    if not layout_match and not shape_match and not cube_match and inputs is None:
        return None
    if shape_match:
        m, n, k = (int(shape_match.group(1)), int(shape_match.group(2)), int(shape_match.group(3)))
    elif cube_match:
        m = n = k = int(cube_match.group(1))
    else:
        return None
    fmt = formats[0]
    layout = layout_match.group(1) if layout_match else "NN"
    qid = str(question.get("id"))
    return {
        "cell_id": f"question/{qid}/{fmt}/{m}x{n}x{k}/{layout}/{inputs or 'normal'}",
        "format": fmt,
        "layout": layout,
        "m": m,
        "n": n,
        "k": k,
        "input_set": inputs or "normal",
    }


def run_question(question, runner=None):
    name = executor_for(question)
    qid = str((question or {}).get("id"))
    if not name:
        return {
            "status": "needs-executor",
            "coverage_status": "needs-executor",
            "wall_reason": "no executor for this question tag",
            "metric": None,
            "question_id": qid,
        }
    if name in ("format-spec", "home-format"):
        formats = question_formats(question) or ["fp8_e4m3"]
        censuses = []
        for fmt in formats:
            census = format_code_census(fmt)
            if census:
                censuses.append(census)
        if not censuses:
            return {
                "status": "needs-executor",
                "coverage_status": "needs-executor",
                "wall_reason": "no format spec available to compute this question",
                "executor": name,
                "metric": None,
                "question_id": qid,
            }
        return {
            "status": "computed",
            "coverage_status": "computed",
            "metric": None,
            "executor": name,
            "run_path": "computed",
            "computed": censuses,
            "device_run": False,
            "question_id": qid,
            "wall_reason": None,
        }
    spec = device_spec(question)
    if spec is None:
        return {
            "status": "needs-executor",
            "coverage_status": "needs-executor",
            "wall_reason": (
                "question does not name a format, shape, layout, or input set "
                "for its own device cell"
            ),
            "executor": name,
            "metric": None,
            "question_id": qid,
            "device_run": False,
        }
    if runner is None:
        return {
            "status": "needs-executor",
            "coverage_status": "needs-executor",
            "wall_reason": f"{name} needs a device runner",
            "executor": name,
            "metric": None,
            "question_id": qid,
            "device_cell_id": spec["cell_id"],
            "device_run": False,
        }
    cell = {
        "id": spec["cell_id"],
        "format": spec["format"],
        "family": "pick_atlas",
        "layout": spec["layout"],
        "m": spec["m"],
        "n": spec["n"],
        "k": spec["k"],
    }
    outcome = dict(runner.run(cell, size=max(spec["m"], spec["n"], spec["k"]), reps=5, stage=2))
    outcome["executor"] = name
    outcome["question_id"] = qid
    outcome["device_cell_id"] = spec["cell_id"]
    outcome["device_run"] = outcome.get("status") == "ok"
    status = outcome.get("status")
    if status == "emulated" and (outcome.get("emulation") or {}).get("verified"):
        outcome["coverage_status"] = "emulated"
        outcome["device_run"] = False
    elif status == "ok" and outcome.get("device_run") and outcome.get("run_path") != "emulated":
        outcome["coverage_status"] = "measured"
    elif status in ("needs-emulation", "not-applicable"):
        outcome["coverage_status"] = status
    else:
        outcome["coverage_status"] = "wall"
        outcome["device_run"] = False
    return outcome
