"""Question executors. Every catalog tag has one generic experiment."""
from __future__ import annotations

import hashlib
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


def executor_for(question):
    return TAG_EXECUTORS.get((question or {}).get("tag"))


def code_sha(name):
    blob = (HERE / "executors.py").read_bytes() + str(name or "").encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def run_question(question, runner=None):
    name = executor_for(question)
    if not name:
        return {
            "status": "needs-executor",
            "coverage_status": "needs-executor",
            "wall_reason": "no executor for this question tag",
            "metric": None,
        }
    if name in ("format-spec", "home-format"):
        finite = 0
        for code in range(256):
            exp = (code >> 3) & 0xF
            mant = code & 0x7
            if exp == 0xF and mant == 0x7:
                continue
            finite += 1
        return {
            "status": "ok",
            "coverage_status": "measured",
            "metric": float(finite),
            "metric_unit": "codes",
            "executor": name,
            "run_path": "native",
            "wall_reason": None,
        }
    if runner is None:
        return {
            "status": "needs-executor",
            "coverage_status": "needs-executor",
            "wall_reason": f"{name} needs a device runner",
            "executor": name,
            "metric": None,
        }
    cell = {
        "id": question.get("id"),
        "format": "fp16",
        "family": "pick_atlas",
        "layout": "NN",
    }
    outcome = dict(runner.run(cell, size=32, reps=5, stage=2))
    outcome["executor"] = name
    status = outcome.get("status")
    if status == "ok" and outcome.get("run_path") == "emulated":
        outcome["coverage_status"] = "emulated"
    elif status == "ok":
        outcome["coverage_status"] = "measured"
    elif status in ("needs-emulation", "not-applicable"):
        outcome["coverage_status"] = status
    else:
        outcome["coverage_status"] = "wall"
    return outcome
