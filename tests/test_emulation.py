"""Codec, float64 verification, and suggest --from-run. No GPU."""
from __future__ import annotations

import json
import math

import pytest

torch = pytest.importorskip("torch")

from live_battery.codec import (  # noqa: E402
    can_emulate,
    decode_tensor,
    encode_tensor,
    encode_value,
    float_spec,
    supported_formats,
)
from live_battery.emulate import emulated_gemm, ulp_tensor, verify_against_reference  # noqa: E402
from live_battery.runner import TorchLiveRunner  # noqa: E402
from live_battery.suggest import suggestions_from_run  # noqa: E402
from scripts import validate_suggestions  # noqa: E402


def test_registry_codecs_cover_small_float_and_int_formats():
    formats = supported_formats()
    assert "fp8_e4m3" in formats
    assert "int8" in formats
    assert "fp16" in formats
    assert can_emulate("fp32") is False
    assert can_emulate("posit8") is False
    assert encode_value("int8", 200) == 127
    assert encode_value("fp8_e4m3", 0.3) == 0.3125


def test_fp8_limits_and_specials_follow_the_registry():
    e4 = float_spec("fp8_e4m3")
    e5 = float_spec("fp8_e5m2")
    assert e4["max_finite"] == 448.0
    assert e4["special"]["inf"] is False
    assert e5["max_finite"] == 57344.0
    assert e5["special"]["inf"] is True
    assert encode_value("fp8_e4m3", 448) == 448.0
    assert encode_value("fp8_e4m3", 500) == 448.0
    assert math.isnan(encode_value("fp8_e4m3", float("nan")))
    assert encode_value("fp8_e5m2", 57344) == 57344.0
    assert math.isinf(encode_value("fp8_e5m2", 1e6))
    assert math.isnan(encode_value("fp8_e5m2", float("nan")))


def test_emulated_gemm_verifies_against_float64():
    a = [[0.5, -0.25], [0.125, 0.75]]
    b = [[0.2, 0.4], [-0.1, 0.3]]
    result = emulated_gemm("fp8_e4m3", a, b)
    assert result["verdict"]["verified"] is True
    assert result["verdict"]["reference"] == "torch-float64"
    bad = verify_against_reference(
        "fp8_e4m3", result["inputs"][0], result["inputs"][1],
        torch.full_like(result["output"], 9))
    assert bad["verified"] is False


def test_zeros_shift_and_one_ulp_bias_fail_verification():
    torch.manual_seed(0)
    a = torch.randn(8, 8)
    b = torch.randn(8, 8)
    result = emulated_gemm("fp8_e4m3", a, b)
    assert result["verdict"]["verified"] is True
    qa, qb = result["inputs"]
    good = result["output"]

    zeros = torch.zeros_like(good)
    assert verify_against_reference("fp8_e4m3", qa, qb, zeros)["verified"] is False

    shifted = torch.roll(good, shifts=1, dims=0)
    assert verify_against_reference("fp8_e4m3", qa, qb, shifted)["verified"] is False

    decoded = decode_tensor("fp8_e4m3", good)
    spec = float_spec("fp8_e4m3")
    biased = encode_tensor("fp8_e4m3", decoded + ulp_tensor(decoded, spec))
    assert verify_against_reference("fp8_e4m3", qa, qb, biased)["verified"] is False


def test_all_inf_and_all_nan_outputs_fail_verification():
    torch.manual_seed(1)
    a = torch.randn(8, 8)
    b = torch.randn(8, 8)
    result = emulated_gemm("fp8_e5m2", a, b)
    assert result["verdict"]["verified"] is True
    qa, qb = result["inputs"]
    shape = result["output"].shape
    inf_codes = encode_tensor("fp8_e5m2", torch.full(shape, float("inf")))
    nan_codes = encode_tensor("fp8_e5m2", torch.full(shape, float("nan")))
    assert verify_against_reference("fp8_e5m2", qa, qb, inf_codes)["verified"] is False
    assert verify_against_reference("fp8_e5m2", qa, qb, nan_codes)["verified"] is False
    e4 = emulated_gemm("fp8_e4m3", a, b)
    nan_e4 = encode_tensor("fp8_e4m3", torch.full(e4["output"].shape, float("nan")))
    assert verify_against_reference(
        "fp8_e4m3", e4["inputs"][0], e4["inputs"][1], nan_e4)["verified"] is False


def test_nonfinite_output_is_allowed_only_when_reference_overflows():
    from live_battery.emulate import _check_block

    reference = torch.tensor([[1000.0, 1.0]])
    overflow_inf = torch.tensor([[float("inf"), 1.0]])
    ok, _, _ = _check_block("fp8_e4m3", overflow_inf, reference, 2)
    assert ok is True
    both_inf = torch.tensor([[float("inf"), float("inf")]])
    ok, _, _ = _check_block("fp8_e4m3", both_inf, reference, 2)
    assert ok is False


def test_int8_accumulator_is_not_clamped_to_int8():
    a = torch.full((4, 4), 100.0)
    b = torch.full((4, 4), 100.0)
    result = emulated_gemm("int8", a, b)
    assert int(result["output"].max()) == 4 * 100 * 100
    assert int(result["output"].max()) > 127
    assert result["output"].dtype == torch.int32
    assert result["verdict"]["verified"] is True


def test_native_fp8_path_is_not_replaced_by_emulation():
    from tests.test_live_battery import FakeTorch
    import battery_scheduler as bs

    runner = TorchLiveRunner(torch_mod=FakeTorch(), device_index=0)
    path, reason = runner.path_for("fp8_e4m3")
    assert path == "native"
    assert reason is None
    cell = bs.make_cell("fp8_e4m3", "pick_atlas", 32, "NN", m=32, n=32, k=32)
    out = runner.run(cell, size=32, reps=5, stage=1)
    assert out["status"] == "ok"
    assert out["run_path"] == "native"
    assert out["compute_path"] == "torch._scaled_mm"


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
