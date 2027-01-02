"""CPU-only tests for the live cell harness. No GPU and no real torch."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import battery_scheduler as bs
from live_battery.census import probe_device_census
from live_battery.device import pin_selected_device, torch_index_for
from live_battery.hygiene import (
    SIZE_CAP_BYTES,
    compact_run_summary,
    redact_text,
    write_submission_artifacts,
)
from live_battery.runner import TorchLiveRunner, summarize_reps, throughput
from live_battery.sampler import PowerSampler, read_hwmon_sample

FIX = ROOT / "tests" / "fixtures" / "inventory" / "owner-rig.json"


class FakeTensor:
    def __init__(self, shape, dtype="fp32"):
        self.shape = shape
        self.dtype = dtype
        self.device = "cuda:0"

    def transpose(self, a, b):
        return FakeTensor((self.shape[1], self.shape[0]), self.dtype)

    def contiguous(self):
        return self

    def to(self, dtype):
        return FakeTensor(self.shape, dtype)


class FakeEvent:
    def __init__(self, enable_timing=False):
        self.enable_timing = enable_timing

    def record(self):
        return None

    def elapsed_time(self, other):
        return 2.0

    def synchronize(self):
        return None


class FakeCuda:
    Event = FakeEvent

    def is_available(self):
        return True

    def device_count(self):
        return 1

    def synchronize(self):
        return None

    def get_device_properties(self, index):
        return SimpleNamespace(name="Fake Radeon", gcnArchName="gfx1201:sramecc+")


class FakeTorch:
    float32 = "fp32"
    float16 = "fp16"
    bfloat16 = "bf16"
    float64 = "fp64"
    int8 = "int8"
    float8_e4m3fn = "fp8_e4m3"
    float8_e5m2 = "fp8_e5m2"
    cuda = FakeCuda()

    def randn(self, m, n, device=None, dtype=None):
        return FakeTensor((m, n), dtype or self.float32)

    def randint(self, low, high, shape, dtype=None, device=None):
        return FakeTensor(shape, dtype or self.int8)

    def tensor(self, value, device=None, dtype=None):
        return FakeTensor((1,), dtype)

    def matmul(self, a, b):
        return a

    def _int_mm(self, a, b):
        return a

    def _scaled_mm(self, a, b, scale_a=None, scale_b=None, out_dtype=None):
        return a


def test_timing_math_median_and_throughput():
    stats = summarize_reps([0.4, 0.2, 0.3])
    assert stats["median_s"] == 0.3
    assert stats["min_s"] == 0.2
    assert stats["max_s"] == 0.4
    rate = throughput(64, 0.001)
    assert rate["unit"] == "TFLOP/s"
    assert rate["value"] > 0
    tops = throughput(64, 0.001, integer=True)
    assert tops["unit"] == "TOP/s"


def test_missing_torch_is_wall_not_faked():
    runner = TorchLiveRunner(torch_mod=None)
    # Force the missing-device path even if a later import succeeds.
    runner.torch = None
    runner.ready = False
    runner.ready_reason = "no torch device"
    cell = bs.make_cell("fp16", "pick_atlas", 64, "NN")
    out = runner.run(cell, size=64, reps=5, stage=1)
    assert out["status"] == "wall"
    assert out["wall_reason"] == "no torch device"
    assert out["simulated"] is False
    assert out["elapsed_s"] == 0.0


def test_fake_torch_native_fp16_records_reps_and_device():
    runner = TorchLiveRunner(torch_mod=FakeTorch(), device_index=0)
    cell = bs.make_cell("fp16", "pick_atlas", 64, "TN")
    out = runner.run(cell, size=64, reps=5, stage=2)
    assert out["status"] == "ok"
    assert out["run_path"] == "native"
    assert len(out["elapsed_reps_s"]) == 5
    assert out["elapsed_median_s"] == 0.002
    assert out["metric_unit"] == "TFLOP/s"
    assert out["device_name"] == "Fake Radeon"
    assert out["gfx_id"] == "gfx1201"
    assert out["warmup"] == 3


def test_unsupported_format_is_skipped_or_emulated():
    runner = TorchLiveRunner(torch_mod=FakeTorch(), device_index=0)
    cell = bs.make_cell("posit8", "pick_atlas", 64, "NN")
    out = runner.run(cell, size=64, reps=1, stage=1)
    assert out["status"] in ("ok", "skipped")
    if out["status"] == "ok":
        assert out["run_path"] == "emulated"
        assert "upcast" in (out.get("emulation") or "")
    else:
        assert "skipped: unsupported" in (out.get("wall_reason") or "")


def test_non_gemm_family_stays_wall():
    runner = TorchLiveRunner(torch_mod=FakeTorch(), device_index=0)
    cell = bs.make_cell("fp16", "power_state_hold", 64, "NN")
    out = runner.run(cell, size=64, reps=1, stage=1)
    assert out["status"] == "wall"
    assert "non-GEMM" in out["wall_reason"]


def test_census_probes_selected_device_not_other_profiles():
    runner = TorchLiveRunner(torch_mod=FakeTorch(), device_index=0)
    census = probe_device_census(runner, formats=["fp16", "fp32", "posit8"])
    assert census["formats"]["fp16"]["census_source"] == "selected-device-probe"
    assert census["formats"]["fp16"]["run_path"] == "native"
    assert census["formats"]["fp32"]["run_path"] == "native"
    assert "profile.json" not in json.dumps(census)


def test_device_mapping_and_pin_sets_visible_devices():
    device = {
        "stable_id": "pci-9070",
        "hip_index": 0,
        "pci": "0000:03:00.0",
        "arch": "gfx1201",
        "vendor": "amd",
        "name": "RX 9070 XT",
    }
    agents = [
        {"arch": "gfx1201", "pci": "0000:03:00.0"},
        {"arch": "gfx1036", "pci": "0000:0c:00.0"},
    ]
    assert torch_index_for(device, agents=agents) == 0
    env = {}
    pin = pin_selected_device(device, agents=agents, env=env)
    assert env["HIP_VISIBLE_DEVICES"] == "0"
    assert pin["torch_index"] == 0
    assert pin["alias_arch"] == "gfx1201"


def test_sampler_reads_fake_sysfs(tmp_path):
    hwmon = tmp_path / "hwmon0"
    hwmon.mkdir()
    (hwmon / "name").write_text("amdgpu\n", encoding="utf-8")
    (hwmon / "power1_average").write_text("18000000\n", encoding="utf-8")
    (hwmon / "temp1_input").write_text("42000\n", encoding="utf-8")
    (hwmon / "temp2_input").write_text("51000\n", encoding="utf-8")
    (hwmon / "freq1_input").write_text("2400000000\n", encoding="utf-8")
    sample = read_hwmon_sample(hwmon)
    assert sample["power_w"] == 18.0
    assert sample["temp_c"] == 42.0
    assert sample["temp_junction_c"] == 51.0
    assert sample["sclk_mhz"] == 2400.0
    sampler = PowerSampler(hwmon=hwmon, hz=20)
    sampler.start()
    time.sleep(0.12)
    series = sampler.stop()
    assert series["n"] >= 1
    assert series["samples"][0]["power_w"] == 18.0


def test_sampler_missing_sensors_are_null(tmp_path):
    sample = read_hwmon_sample(tmp_path / "missing")
    assert sample["power_w"] is None
    assert sample["temp_c"] is None


def test_redaction_and_size_cap(tmp_path):
    home = os.path.expanduser("~")
    text = redact_text(f"census {home}/anychip and /home/cory/anychip-live")
    assert home not in text
    assert "/home/cory" not in text
    assert "[home]" in text
    rows = [{
        "kind": "cell",
        "status": "ok",
        "run_path": "native",
        "cell_id": "fp16/pick_atlas/64/NN",
        "note": f"{home}/secret",
    }]
    summary = {
        "stage": "full",
        "job_id": "job",
        "n_cells": 1,
        "n_results": 1,
        "duration_s": 1.2,
        "power_samples": 4,
    }
    written = write_submission_artifacts(tmp_path, summary, rows)
    assert written["summary_bytes"] < SIZE_CAP_BYTES
    assert written["results_gz_bytes"] < SIZE_CAP_BYTES
    compact = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert compact["stage"] == "full"
    assert compact["counts"]["measured"] == 1
    blob = (tmp_path / "summary.json").read_text(encoding="utf-8")
    assert home not in blob


def test_stage_labels_and_quick_run(tmp_path):
    runner = TorchLiveRunner(torch_mod=FakeTorch(), device_index=0)
    out = tmp_path / "quick"
    summary = bs.run_battery(
        out_dir=str(out), dry_run=False, catalog="fake", seed=1,
        runner=runner, quick=True, job_id="quick-job",
        formats=["fp16"], max_cells=2)
    assert summary["stage"] == "stage-0"
    compact = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert compact["stage"] == "stage-0"
    assert "counts" in compact


def test_live_device_continues_into_battery(tmp_path):
    out = tmp_path / "live-device"
    rc = bs.main([
        "--live", "--catalog", "planned", "--device", "gpu0",
        "--fixtures", str(FIX), "--out", str(out),
        "--formats", "fp16", "--max-cells", "1", "--quick",
        "--job-id", "live-device",
    ])
    assert rc == 0
    assert (out / "stage0.json").is_file()
    assert (out / "summary.json").is_file()
    # The old path stopped after device-plan.json and wrote no stage0.
    stage0 = json.loads((out / "stage0.json").read_text(encoding="utf-8"))
    assert stage0["census"]["profile_sources"] == ["selected-device-probe"]


def test_compact_summary_counts_emulated_and_skipped():
    rows = [
        {"kind": "cell", "status": "ok", "run_path": "native"},
        {"kind": "cell", "status": "ok", "run_path": "emulated"},
        {"kind": "cell", "status": "skipped", "run_path": "unsupported"},
        {"kind": "cell", "status": "wall", "run_path": "native"},
    ]
    compact = compact_run_summary({"stage": "full"}, rows)
    assert compact["counts"] == {
        "measured": 1, "emulated": 1, "skipped": 1, "wall": 1,
    }
