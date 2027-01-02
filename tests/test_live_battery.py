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
from live_battery.device import (
    list_rocm_agents,
    pin_selected_device,
    torch_index_for,
    verify_pinned_device,
)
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
    def __init__(self, shape, dtype="fp32", stride=None):
        self.shape = shape
        self.dtype = dtype
        self.device = "cuda:0"
        if stride is None:
            if len(shape) == 2:
                rows, cols = shape
                stride = (cols, 1)
            else:
                stride = (1,)
        self.stride_vals = tuple(stride)

    def stride(self):
        return self.stride_vals

    def transpose(self, a, b):
        shape = list(self.shape)
        stride = list(self.stride_vals)
        shape[a], shape[b] = shape[b], shape[a]
        stride[a], stride[b] = stride[b], stride[a]
        return FakeTensor(tuple(shape), self.dtype, stride=tuple(stride))

    def contiguous(self):
        rows, cols = self.shape
        return FakeTensor(self.shape, self.dtype, stride=(cols, 1))

    def to(self, dtype):
        return FakeTensor(self.shape, dtype, stride=self.stride_vals)

    def tolist(self):
        rows, cols = self.shape
        return [[0.25 for _ in range(cols)] for _ in range(rows)]

    def detach(self):
        return self

    def cpu(self):
        return self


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

    def __init__(self, name="Fake Radeon", pci=None):
        self._name = name
        self._pci = pci

    def is_available(self):
        return True

    def device_count(self):
        return 1

    def synchronize(self):
        return None

    def get_device_name(self, index):
        return self._name

    def get_device_properties(self, index):
        return SimpleNamespace(
            name=self._name, gcnArchName="gfx1201:sramecc+", pci_bus_id=self._pci)


class FakeTorch:
    float32 = "fp32"
    float16 = "fp16"
    bfloat16 = "bf16"
    float64 = "fp64"
    int8 = "int8"
    float8_e4m3fn = "fp8_e4m3"
    float8_e5m2 = "fp8_e5m2"

    def __init__(self, name="Fake Radeon", pci=None):
        self.cuda = FakeCuda(name=name, pci=pci)

    def randn(self, m, n, device=None, dtype=None):
        return FakeTensor((m, n), dtype or self.float32)

    def randint(self, low, high, shape, dtype=None, device=None):
        return FakeTensor(shape, dtype or self.int8)

    def tensor(self, value, device=None, dtype=None):
        if isinstance(value, list) and value and isinstance(value[0], list):
            return FakeTensor((len(value), len(value[0])), dtype or self.float32)
        return FakeTensor((1,), dtype)

    def matmul(self, a, b):
        return a

    def _int_mm(self, a, b):
        return a

    def _scaled_mm(self, a, b, scale_a=None, scale_b=None, out_dtype=None):
        self.last_fp8_out_dtype = out_dtype
        return FakeTensor(getattr(a, "shape", (1, 1)), out_dtype or getattr(a, "dtype", None))


def test_live_device_label_uses_backend_pci_and_inventory_id():
    label = bs.live_device_label(
        {
            "vendor": "amd",
            "pci": "0000:03:00.0",
            "aliases": ["gpu0", "gfx1201"],
            "stable_id": "pci:0000:03:00.0:1002:744c",
        },
        {"hip_index": 1, "pci": "0000:03:00.0"},
    )
    assert label == "torch:hip:1 pci=0000:03:00.0 id=gpu0"
    assert "vulkan" not in label


def test_boundary_records_found_versions_apart_from_pins():
    stack = bs.load_stack_defaults()
    row = bs.boundary_fields(
        {"shape": 64, "layout": "NT", "accumulator": "fp32"},
        "job",
        "torch:hip:0 pci=0000:03:00.0 id=gpu0",
        stack,
    )
    assert row["rocm_pin"] == stack["pins"]["rocm"]
    assert row["clang_pin"] == stack["pins"]["clang"]
    assert row["rocm"] == stack["found"]["rocm"]
    assert row["clang"] == stack["found"]["clang"]
    assert row["device"].startswith("torch:hip:")


def test_short_cell_power_uses_samples_in_the_window():
    sampler = PowerSampler(hwmon=None, hz=4)
    sampler.started = 100.0
    sampler.samples = [
        {"t_s": 0.01, "power_w": 40.0},
        {"t_s": 0.40, "power_w": 90.0},
    ]
    assert sampler.average_power(0.0, 0.05) == 40.0
    assert sampler.average_power(0.10, 0.20) is None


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
    out = runner.run(cell, size=64, reps=1, stage=2)
    assert out["status"] == "ok"
    assert out["run_path"] == "native"
    assert len(out["elapsed_reps_s"]) == 5
    assert out["reps"] == 5
    assert out["elapsed_median_s"] == 0.002
    assert out["elapsed_min_s"] == 0.002
    assert out["elapsed_max_s"] == 0.002
    assert out["inner_iters"] == 32
    assert out["metric_unit"] == "TFLOP/s"
    assert out["device_name"] == "Fake Radeon"
    assert out["gfx_id"] == "gfx1201"
    assert out["warmup"] == 3


def test_unsupported_format_is_needs_emulation():
    runner = TorchLiveRunner(torch_mod=FakeTorch(), device_index=0)
    cell = bs.make_cell("posit8", "pick_atlas", 64, "NN")
    out = runner.run(cell, size=64, reps=1, stage=1)
    assert out["status"] == "needs-emulation"
    assert out["run_path"] == "needs-emulation"
    assert "posit8" in (out["wall_reason"] or "")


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
        {"arch": "gfx1036", "pci": "0000:0c:00.0", "name": "AMD Radeon Graphics"},
        {"arch": "gfx1201", "pci": "0000:03:00.0", "name": "AMD Radeon RX 9070 XT"},
        {"arch": "gfx1010", "pci": "0000:04:00.0", "name": "AMD Radeon RX 5700 XT"},
    ]
    assert torch_index_for(device, agents=agents) == 1
    env = {}
    pin = pin_selected_device(device, agents=agents, env=env)
    assert env["HIP_VISIBLE_DEVICES"] == "1"
    assert pin["torch_index"] == 0
    assert pin["hip_index"] == 1
    assert pin["alias_arch"] == "gfx1201"
    seen = verify_pinned_device(
        device,
        pin,
        FakeTorch(name="AMD Radeon RX 9070 XT", pci="0000:03:00.0"),
    )
    assert seen["name"] == "AMD Radeon RX 9070 XT"
    try:
        verify_pinned_device(
            device,
            pin,
            FakeTorch(name="AMD Radeon Graphics", pci="0000:0c:00.0"),
        )
    except ValueError as exc:
        assert "mismatch" in str(exc)
    else:
        raise AssertionError("expected a torch device mismatch")


def test_torch_index_vulkan_name_matches_torch_name():
    device = {
        "name": "AMD Radeon RX 9070 XT (RADV GFX1201)",
        "arch": "gfx1201",
        "pci": None,
    }
    agents = [
        {"name": "AMD Radeon RX 9070 XT", "arch": "gfx1201"},
        {"name": "AMD Radeon RX 5700 XT", "arch": "gfx1010:xnack-"},
        {"name": "AMD Ryzen 9 9900X3D 12-Core Processor", "arch": "gfx1036"},
    ]
    assert torch_index_for(device, agents=agents) == 0


def test_torch_index_falls_back_to_arch():
    device = {"name": "Unknown label", "arch": "gfx1201"}
    agents = [
        {"name": "AMD Radeon RX 5700 XT", "arch": "gfx1010"},
        {"name": "AMD Radeon RX 9070 XT", "arch": "gfx1201"},
    ]
    assert torch_index_for(device, agents=agents) == 1


def test_list_rocm_agents_uses_torch_when_adapter_empty(monkeypatch):
    class FakeAdapter:
        def enumerate_devices(self):
            return {"devices": [{"name": None, "pci": None}]}

    monkeypatch.setattr("adapters.rocm.RocmAdapter", FakeAdapter)
    monkeypatch.setattr(
        "live_battery.device.list_torch_agents",
        lambda: [{"name": "X"}],
    )
    assert list_rocm_agents() == [{"name": "X"}]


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


def test_sampler_does_not_fall_back_to_another_amdgpu(tmp_path):
    from live_battery.sampler import find_hwmon

    root = tmp_path / "hwmon"
    igpu = root / "hwmon0"
    igpu.mkdir(parents=True)
    (igpu / "name").write_text("amdgpu\n", encoding="utf-8")
    device = tmp_path / "devices" / "0000:0c:00.0"
    device.mkdir(parents=True)
    (igpu / "device").symlink_to(device)
    assert find_hwmon(root, pci="0000:03:00.0") is None
    sampler = PowerSampler(pci="0000:03:00.0", hwmon_root=root)
    series = sampler.series()
    assert series["hwmon"] is None
    assert "0000:03:00.0" in (series["power_unavailable"] or "")
    assert find_hwmon(root, pci="0000:0c:00.0") == igpu


def test_redaction_and_size_cap(tmp_path):
    home = os.path.expanduser("~")
    text = redact_text(f"census {home}/anychip and /home/cory/anychip-live")
    assert home not in text
    assert "/home/cory" not in text
    assert "~" in text
    assert "/home/" not in text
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
    todo = json.loads((tmp_path / "emulation-todo.json").read_text(encoding="utf-8"))
    assert todo["reason"] == "no native path and no verified emulation yet"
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


def test_layout_keeps_transposed_strides():
    from live_battery.runner import _apply_layout

    base_a = FakeTensor((8, 8))
    base_b = FakeTensor((8, 8))
    nn_a, nn_b = _apply_layout(base_a, base_b, "NN")
    tn_a, tn_b = _apply_layout(base_a, base_b, "TN")
    nt_a, nt_b = _apply_layout(base_a, base_b, "NT")
    tt_a, tt_b = _apply_layout(base_a, base_b, "TT")
    assert nn_a.stride() == (8, 1) and nn_b.stride() == (8, 1)
    assert tn_a.stride() == (1, 8) and tn_b.stride() == (8, 1)
    assert nt_a.stride() == (8, 1) and nt_b.stride() == (1, 8)
    assert tt_a.stride() == (1, 8) and tt_b.stride() == (1, 8)
    # contiguous() would have restored NN strides and hidden the layout.
    assert tn_a.stride() != tn_a.contiguous().stride()


def test_live_without_torch_stops_at_preflight(tmp_path, capsys):
    out = tmp_path / "live-device"
    rc = bs.main([
        "--live", "--catalog", "planned", "--device", "gpu0",
        "--fixtures", str(FIX), "--out", str(out),
        "--formats", "fp16", "--max-cells", "1", "--quick",
        "--job-id", "live-device",
    ])
    assert rc == 2
    text = capsys.readouterr().out + capsys.readouterr().err
    assert "torch" in text.lower()
    assert not (out / "results.jsonl").exists()


def test_compact_summary_counts_emulated_and_skipped():
    rows = [
        {"kind": "cell", "status": "ok", "run_path": "native"},
        {"kind": "cell", "status": "ok", "run_path": "emulated"},
        {"kind": "cell", "status": "needs-emulation", "run_path": "needs-emulation",
         "format": "posit8"},
        {"kind": "cell", "status": "wall", "run_path": "native"},
    ]
    compact = compact_run_summary({"stage": "full"}, rows)
    assert compact["counts"] == {
        "measured": 1, "emulated": 1, "needs_emulation": 1,
        "not_applicable": 0, "wall": 1,
    }


def test_native_cell_records_tensor_dtypes_and_layout():
    runner = TorchLiveRunner(torch_mod=FakeTorch(), device_index=0)
    cell = bs.make_cell("fp16", "pick_atlas", 64, "TN")
    out = runner.run(cell, size=32, reps=5, stage=1)
    assert out["status"] == "ok"
    assert out["layout"] == "TN"
    assert out["a_dtype"] == "fp16"
    assert out["b_dtype"] == "fp16"
    assert out["out_dtype"] == "fp16"
    assert out["compute_path"] == "torch.matmul"


def test_fp16_cell_fails_when_tensors_are_fp32():
    runner = TorchLiveRunner(torch_mod=FakeTorch(), device_index=0)
    real = runner._make_inputs

    def as_fp32(fmt, size, layout, compute_fmt=None, shape=None):
        a, b = real("fp32", size, layout, shape=shape)
        return a, b

    runner._make_inputs = as_fp32
    cell = bs.make_cell("fp16", "pick_atlas", 64, "NN")
    out = runner.run(cell, size=32, reps=5, stage=1)
    assert out["status"] == "wall"
    assert "a_dtype" in out["wall_reason"]
    assert out["a_dtype"] == "fp32"


def test_int8_metric_unit_is_tops():
    runner = TorchLiveRunner(torch_mod=FakeTorch(), device_index=0)
    cell = bs.make_cell("int8", "pick_atlas", 64, "NN")
    out = runner.run(cell, size=32, reps=5, stage=1)
    assert out["status"] == "ok"
    assert out["metric_unit"] == "TOP/s"
    assert out["compute_path"] == "torch._int_mm"


def test_isa_format_is_not_applicable_on_gpu():
    runner = TorchLiveRunner(
        torch_mod=FakeTorch(), device_index=0,
        device_info={"class": "dgpu"})
    cell = bs.make_cell("amx_tile_int8", "pick_atlas", 64, "NN")
    out = runner.run(cell, size=32, reps=5, stage=1)
    assert out["status"] == "not-applicable"
    assert out["run_path"] == "not-applicable"
    census = probe_device_census(runner, formats=["amx_tile_int8", "fp16"])
    assert census["formats"]["amx_tile_int8"]["run_path"] == "not-applicable"
    assert census["formats"]["fp16"]["run_path"] == "native"


def test_gfx1201_fp8_probe_uses_ocp_dtype_and_records_exception():
    from live_battery.runner import _dtype_for

    class Boom(FakeTorch):
        def _scaled_mm(self, a, b, scale_a=None, scale_b=None, out_dtype=None):
            raise RuntimeError("hipBLASLt does not support this fp8 shape")

    torch = Boom()
    assert _dtype_for(torch, "fp8_e4m3", "gfx1201") == "fp8_e4m3"
    runner = TorchLiveRunner(torch_mod=torch, device_index=0)
    assert runner.gfx_id == "gfx1201"
    path, reason = runner.path_for("fp8_e4m3")
    assert path == "needs-emulation"
    assert "hipBLASLt does not support this fp8 shape" in reason
    census = probe_device_census(runner, formats=["fp8_e4m3"])
    assert "hipBLASLt does not support this fp8 shape" in census["formats"]["fp8_e4m3"]["reason"]


def test_deep_sizes_follow_free_vram():
    assert bs.deep_sizes_for("fp16", free_bytes=None) == (4096, 8192, 16384)
    assert bs.deep_sizes_for("fp16", free_bytes=1024) == (4096, 8192)
    assert bs.deep_sizes_for("posit8", free_bytes=None) == ()
    cells = bs.planned_catalog(deep=True, free_bytes=1024)
    sizes = {c["size"] for c in cells if c["format"] == "fp16"}
    assert {64, 256, 1024, 2048, 4096, 8192} <= sizes
    assert 16384 not in sizes
    default = {c["size"] for c in bs.planned_catalog() if c["format"] == "fp16"}
    assert default == {64, 256, 1024, 2048}


def test_battery_record_has_top_level_layout(tmp_path):
    out = tmp_path / "layout"
    bs.run_battery(out_dir=str(out), dry_run=True, catalog="fake", seed=1,
                   job_id="layout-job", max_cells=1)
    rows = [
        json.loads(line)
        for line in (out / "results.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    cells = [r for r in rows if r.get("kind") == "cell"]
    assert cells
    assert cells[0]["layout"] in ("NN", "TN", "NT", "TT")


def test_hipblaslt_workspace_defaults_to_32_mib(monkeypatch):
    from live_battery.blas import ensure_hipblaslt_workspace

    monkeypatch.delenv("HIPBLASLT_WORKSPACE_SIZE", raising=False)
    assert ensure_hipblaslt_workspace() == 32768
    monkeypatch.setenv("HIPBLASLT_WORKSPACE_SIZE", "1024")
    assert ensure_hipblaslt_workspace() == 32768
    monkeypatch.setenv("HIPBLASLT_WORKSPACE_SIZE", "81920")
    assert ensure_hipblaslt_workspace() == 81920


def test_native_cell_records_blas_backend_and_workspace(monkeypatch):
    monkeypatch.delenv("HIPBLASLT_WORKSPACE_SIZE", raising=False)
    runner = TorchLiveRunner(torch_mod=FakeTorch(), device_index=0)
    cell = bs.make_cell("fp16", "pick_atlas", 32, "NN")
    out = runner.run(cell, size=32, reps=5, stage=1)
    assert out["status"] == "ok"
    assert out["hipblaslt_workspace_kib"] >= 4096
    assert "blas_backend" in out
    assert out["workspace"]["HIPBLASLT_WORKSPACE_SIZE"]


def test_gfx12_never_selects_fnuz_fp8():
    from live_battery.runner import _dtype_for

    class Both(FakeTorch):
        float8_e4m3fnuz = "fp8_e4m3_fnuz"
        float8_e5m2fnuz = "fp8_e5m2_fnuz"

    torch = Both()
    assert _dtype_for(torch, "fp8_e4m3", "gfx1201") == "fp8_e4m3"
    assert _dtype_for(torch, "fp8_e4m3_fnuz", "gfx1201") is None
    assert _dtype_for(torch, "fp8_e5m2_fnuz", "gfx1201") is None
    assert _dtype_for(torch, "fp8_e4m3", "gfx942") == "fp8_e4m3_fnuz"


def test_deep_catalog_includes_nonsquare_hand_shape():
    cells = bs.planned_catalog(deep=True, free_bytes=1024)
    shapes = {c["shape"] for c in cells if c["format"] == "fp16"}
    assert "2048x2048x4096" in shapes
    assert "4096^3" in shapes
    assert "8192^3" in shapes
    nonsquare = [c for c in cells if c["shape"] == "2048x2048x4096" and c["format"] == "fp16"]
    assert nonsquare
    assert nonsquare[0]["m"] == 2048 and nonsquare[0]["k"] == 4096


def test_pinned_census_fails_more_than_ten_percent_below(tmp_path):
    from live_battery.pinned_census import compare_pinned, load_reference, main

    reference = load_reference()
    assert reference["provenance"] == "hand-run, owner rig"
    assert reference["fail_below_fraction"] == 0.9
    assert "90%" in reference["tolerance"]
    gated = {cell["id"]: cell["metric"] for cell in reference["cells"] if cell.get("gate")}
    assert gated["fp16/2048^3/NN"] == 110.6
    assert gated["fp16/2048^3/NT"] == 111.7
    assert gated["fp16/2048^3/TN"] == 108.5
    assert gated["fp16/2048^3/TT"] == 38.25
    assert gated["fp16/4096^3/NN"] == 135.41
    assert gated["fp16/4096^3/NT"] == 100.8
    assert gated["bf16/4096^3/NT"] == 100.7
    nn = next(cell for cell in reference["cells"] if cell["id"] == "fp16/4096^3/NN")
    assert 131.9 >= nn["metric"] * 0.9
    assert 131.9 <= nn["metric"] * 1.15
    prose = [cell for cell in reference["cells"] if cell["id"].startswith("fp16/2048^3/") and cell["layout"] != "NN"]
    assert prose and all("prose-only" in (cell.get("method_note") or "") for cell in prose)
    fp8 = [cell for cell in reference["cells"] if cell["format"].startswith("fp8") and cell.get("out_dtype") == "float32"]
    assert fp8
    assert any(cell.get("out_dtype") == "bfloat16" for cell in reference["cells"])
    good = [
        {"id": cell["id"], "metric": cell["metric"], "status": "ok"}
        for cell in reference["cells"]
    ]
    assert compare_pinned(reference, good)["ok"] is True
    low = [dict(row) for row in good]
    low[0]["metric"] = reference["cells"][0]["metric"] * 0.89
    report = compare_pinned(reference, low)
    assert report["ok"] is False
    assert report["fail_below_fraction"] == 0.9
    assert "90%" in report["tolerance"]
    path = tmp_path / "low.json"
    path.write_text(json.dumps(low), encoding="utf-8")
    assert main(["--pinned", "--measurements", str(path)]) == 1
    good_path = tmp_path / "good.json"
    good_path.write_text(json.dumps(good), encoding="utf-8")
    assert main(["--pinned", "--measurements", str(good_path), "--json"]) == 0


def test_joe_timing_uses_three_warmups_and_seven_reps():
    runner = TorchLiveRunner(torch_mod=FakeTorch(), device_index=0)
    cell = bs.make_cell("fp16", "pick_atlas", 32, "NN")
    cell["timing"] = "joe"
    out = runner.run(cell, size=32, reps=7, stage=2)
    assert out["status"] == "ok"
    assert out["warmup"] == 3
    assert out["reps"] == 7
    assert out["inner_iters"] == 1
    assert out["timing"] == "joe"


def test_pin_clocks_restores_auto_without_sudo(monkeypatch):
    from live_battery import clocks

    calls = []

    def fake_run(args):
        calls.append(list(args))
        class Proc:
            returncode = 0
            stdout = "high"
            stderr = ""
        return Proc()

    monkeypatch.setattr(clocks.shutil, "which", lambda name: "/usr/bin/rocm-smi")
    monkeypatch.setattr(clocks, "_run", fake_run)
    pinned = clocks.pin_clocks_high()
    restored = clocks.restore_perf_level_auto()
    assert pinned["pinned"] is True
    assert pinned["sudo"] is False
    assert restored["restored"] is True
    assert any(call[-2:] == ["--setperflevel", "high"] for call in calls)
    assert any(call[-2:] == ["--setperflevel", "auto"] for call in calls)


def test_fp8_and_int8_use_column_major_b_views():
    runner = TorchLiveRunner(torch_mod=FakeTorch(), device_index=0)
    for fmt in ("fp8_e4m3", "fp8_e5m2", "int8"):
        cell = bs.make_cell(fmt, "pick_atlas", 32, "NN", m=32, n=32, k=32)
        out = runner.run(cell, size=32, reps=5, stage=1)
        assert out["status"] == "ok", out.get("wall_reason")
        assert out["b_stride"][0] == 1
        assert out["b_view"] is True
        assert out["requested_layout"] == "NN"
        assert out["physical_layout"] == "NT"
        assert out["layout"] == "NT"
        if fmt == "int8":
            assert out["compute_path"] == "torch._int_mm"
        else:
            assert out["compute_path"] == "torch._scaled_mm"
            assert "fnuz" not in (out["a_dtype"] or "")
            assert runner.torch.last_fp8_out_dtype == "fp32"
        if fmt == "int8":
            diag = out["int8_diagnostics"]
            assert diag["input_generator"] == "torch.randint(-8, 8)"
            assert diag["b_operand"] == "bi.t()"
            assert diag["dispatched_op"] == "torch._int_mm(ai, bi.t())"


def test_scaled_mm_missing_is_an_explicit_reason():
    class NoScaled(FakeTorch):
        _scaled_mm = None

    torch = NoScaled()
    runner = TorchLiveRunner(torch_mod=torch, device_index=0)
    path, reason = runner.path_for("fp8_e4m3")
    assert path == "needs-emulation"
    assert "torch._scaled_mm is not available" in reason


def test_layout_nt_keeps_transpose_views_and_records_strides():
    runner = TorchLiveRunner(torch_mod=FakeTorch(), device_index=0)
    cell = bs.make_cell("fp16", "pick_atlas", 32, "NT")
    out = runner.run(cell, size=32, reps=5, stage=1)
    assert out["status"] == "ok"
    assert out["layout"] == "NT"
    assert out["a_view"] is False
    assert out["b_view"] is True
    assert out["b_stride"][0] == 1
    assert out["timing_sync"]
    assert out["flop_count"] == 2 * 32 * 32 * 32 * out["inner_iters"]


def test_census_prints_skip_reason_and_flags_suspect_high(tmp_path, capsys):
    from live_battery.pinned_census import compare_pinned, load_reference, main

    reference = load_reference()
    rows = [
        {"id": cell["id"], "metric": cell["metric"], "status": "ok"}
        for cell in reference["cells"]
    ]
    rows[2]["metric"] = None
    rows[2]["wall_reason"] = "RuntimeError: torch._scaled_mm is not available in this torch build"
    rows[0]["metric"] = reference["cells"][0]["metric"] * 1.16
    report = compare_pinned(reference, rows)
    assert report["ok"] is False
    high = next(row for row in report["cells"] if row["id"] == reference["cells"][0]["id"])
    assert high["suspect_high"] is True
    assert high["status"] == "suspect-high"
    missing = next(row for row in report["cells"] if row["metric"] is None)
    assert "torch._scaled_mm is not available" in missing["wall_reason"]
    path = tmp_path / "mixed.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    assert main(["--pinned", "--measurements", str(path)]) == 1
    printed = capsys.readouterr().out
    assert "SUSPECT-HIGH" in printed
    assert "torch._scaled_mm is not available" in printed


def test_fp8_nn_and_nt_share_physical_layout_and_tn_is_not_applicable():
    runner = TorchLiveRunner(torch_mod=FakeTorch(), device_index=0)
    nn = runner.run(bs.make_cell("fp8_e4m3", "pick_atlas", 32, "NN"), size=32, reps=5, stage=1)
    nt = runner.run(bs.make_cell("fp8_e4m3", "pick_atlas", 32, "NT"), size=32, reps=5, stage=1)
    tn = runner.run(bs.make_cell("int8", "pick_atlas", 32, "TN"), size=32, reps=5, stage=1)
    tt = runner.run(bs.make_cell("fp8_e5m2", "pick_atlas", 32, "TT"), size=32, reps=5, stage=1)
    assert nn["physical_layout"] == nt["physical_layout"] == "NT"
    assert nn["status"] == "ok" and nt["status"] == "ok"
    assert tn["status"] == "not-applicable"
    assert tt["status"] == "not-applicable"
    assert "rejects transposed A" in tn["wall_reason"]
    assert tn["needs_executor"] == "hipblaslt-direct"
    assert tt["needs_executor"] == "hipblaslt-direct"


def test_planned_catalog_dedupes_identical_fp8_layouts():
    cells = bs.planned_catalog()
    fp8 = [c for c in cells if c["format"] == "fp8_e4m3" and c["family"] == "pick_atlas" and c["shape"] == "64^3"]
    physical = [c["physical_layout"] for c in fp8]
    assert physical.count("NT") == 1
    assert physical.count("TT") == 1
    assert len(fp8) == 2
    kept_nt = next(c for c in fp8 if c["physical_layout"] == "NT")
    assert kept_nt["layout_aliases"]
