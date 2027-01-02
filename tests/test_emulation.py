"""Codec, float64 verification, and suggest --from-run. No GPU."""
from __future__ import annotations

import json
from pathlib import Path

from live_battery.codec import can_emulate, encode_value, supported_formats
from live_battery.emulate import emulated_gemm, verify_against_reference
from live_battery.suggest import suggestions_from_run
from scripts import validate_suggestions


def test_registry_codecs_cover_small_float_and_int_formats():
    formats = supported_formats()
    assert "fp8_e4m3" in formats
    assert "int8" in formats
    assert "fp16" in formats
    assert can_emulate("fp32") is False
    assert encode_value("int8", 200) == 127
    assert encode_value("fp8_e4m3", 0.3) == 0.3125


def test_emulated_gemm_verifies_against_float64():
    a = [[0.5, -0.25], [0.125, 0.75]]
    b = [[0.2, 0.4], [-0.1, 0.3]]
    result = emulated_gemm("fp8_e4m3", a, b)
    assert result["verdict"]["verified"] is True
    assert result["verdict"]["reference"] == "cpu-float64"
    bad = verify_against_reference("fp8_e4m3", result["inputs"][0], result["inputs"][1], [[9.0, 9.0], [9.0, 9.0]])
    assert bad["verified"] is False


def test_suggest_from_run_writes_valid_entries(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "emulation-todo.json").write_text(json.dumps({
        "formats": [{"format": "posit8", "cells": 2, "reason": "no verified path"}],
    }), encoding="utf-8")
    path = suggestions_from_run(run)
    text = path.read_text(encoding="utf-8")
    assert "Emulate posit8" in text
    assert "Nothing was posted" in text
    assert validate_suggestions.validate_path(path) == []
