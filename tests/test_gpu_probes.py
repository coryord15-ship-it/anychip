"""Phase 6 GPU probe harness tests. CPU-only.

Fixture files under tests/fixtures/gpu_probes/ are labelled FIXTURE DATA.
They are not measurements. Live GPU runs are the owner's step.
"""
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import battery_scheduler as bs  # noqa: E402
import gpu_probes  # noqa: E402
import report_card  # noqa: E402
from gpu_probes import fp64_math, frame_time, graphics_pipeline  # noqa: E402
from gpu_probes import memory_model, ray_tracing, video_codec  # noqa: E402
from gpu_probes.common import (  # noqa: E402
    FAMILIES,
    LIVE_COMMANDS,
    frame_percentiles,
    percentile_nearest_rank,
    ulp_error_f64,
)
from gpu_probes.report import apply_report_card_rows  # noqa: E402

FIX = ROOT / "tests" / "fixtures" / "gpu_probes"
FIXTURE_ADAPTERS = ROOT / "tests" / "fixtures" / "adapters" / "owner-roster.json"


def _load(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


def test_fixture_files_are_labelled_not_measurements():
    readme = (FIX / "README.md").read_text(encoding="utf-8")
    assert "FIXTURE DATA" in readme
    assert "not measurements" in readme.lower() or "not a measurement" in readme.lower() or "Do not cite" in readme
    for path in FIX.glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data.get("fixture") is True, path.name
        assert "FIXTURE DATA" in data.get("label", ""), path.name


def test_percentile_nearest_rank_is_order_statistic_not_average():
    xs = [10.0, 10.1, 10.2, 10.3, 10.4, 10.5, 10.6, 10.7, 10.8, 20.0]
    assert percentile_nearest_rank(xs, 50) == 10.4
    scored = frame_percentiles(xs)
    assert scored["p50"] == 10.4
    assert scored["p99"] == 20.0
    assert scored["p99_9"] == 20.0
    assert scored["statistic"] == "nearest_rank_percentile"
    assert "mean" not in scored
    assert "average" not in scored


def test_graphics_pipeline_fixture_parses_compiler_and_throughput():
    rec = graphics_pipeline.score_fixture(_load("graphics_pipeline.json"))
    assert rec["status"] == "ok"
    assert rec["fixture"] is True
    assert rec["kind"] == "kernel_microbench"
    m = rec["metrics"]
    assert m["isa_bytes"] == 2048
    assert m["vgpr"] == 32
    assert m["spills"] == 0
    assert m["raster_mpix_s"] == 1000.0
    assert m["shader_gflops"] == 200.0
    assert m["texture_filter_max_abs_err"] == 0.25
    assert m["features"]["shaderFloat64"] is True
    for key in ("device", "driver", "rocm", "clang", "shape", "date"):
        assert key in rec["boundary"]
    assert rec["status"] != "BLOCKED"


def test_frame_time_fixture_reports_percentiles_per_cause():
    rec = frame_time.score_fixture(_load("frame_time.json"))
    assert rec["status"] == "ok"
    steady = rec["metrics"]["percentiles"]["steady"]
    assert steady["p50"] == 10.4
    assert steady["p99"] == 20.0
    compile_ratio = rec["metrics"]["stutter_p99_ratio"]["shader_compile"]
    assert compile_ratio == 40.0 / 20.0
    assert rec["kind"] == "frame_time"


def test_ray_tracing_fixture_keeps_scene_types_separate():
    rec = ray_tracing.score_fixture(_load("ray_tracing.json"))
    scenes = rec["metrics"]["scenes"]
    assert scenes["primary"]["mrays_s"] == 100.0
    assert scenes["shadow"]["mrays_s"] == 80.0
    assert scenes["reflection"]["mrays_s"] == 60.0
    assert scenes["path"]["mrays_s"] == 20.0
    assert rec["metrics"]["features"]["VK_KHR_ray_tracing_pipeline"] is True
    assert rec["kind"] == "kernel_microbench"


def test_video_codec_hardware_vs_software_and_quality():
    rec = video_codec.score_fixture(_load("video_codec.json"))
    codecs = rec["metrics"]["codecs"]
    assert codecs["h264_decode"]["measured"] == "yes"
    assert codecs["h264_encode"]["measured"] == "yes"
    assert codecs["hevc_decode"]["measured"] == "yes"
    assert codecs["av1_decode"]["measured"] == "yes"
    # Fixture vainfo/encoders list AV1 decode but not AV1 encode.
    assert codecs["av1_encode"]["measured"] == "no"
    assert codecs["av1_encode"]["path"]["vaapi_entrypoint"] is False
    assert rec["metrics"]["quality"]["hevc"]["vmaf"] == 90.0
    assert rec["metrics"]["quality"]["av1"]["vmaf"] is None
    assert rec["metrics"]["quality"]["av1"]["psnr_db"] == 38.0
    assert "AMF" in rec["metrics"]["windows_amf"] or "amf" in rec["note"].lower() or "AMF" in rec["note"]


def test_fp64_ulp_zero_on_exact_fixture_pairs():
    rec = fp64_math.score_fixture(_load("fp64_math.json"))
    assert rec["metrics"]["fp64_gflops"] == 12.5
    assert rec["metrics"]["ulp"]["max_ulp"] == 0.0
    assert rec["kind"] == "kernel_microbench"
    assert ulp_error_f64(1.0, 1.0) == 0.0
    bumped = math.nextafter(1.0, 2.0)
    assert ulp_error_f64(bumped, 1.0) == 1.0
    # Library GEMM units must not appear on this kernel row.
    blob = json.dumps(rec)
    assert "tok/s" not in blob
    assert "library_gemm" not in blob


def test_memory_model_litmus_counts_forbidden_outcomes():
    rec = memory_model.score_fixture(_load("memory_model.json"))
    tests = rec["metrics"]["tests"]
    assert tests["mp"]["forbidden"] == 0
    assert tests["sb"]["forbidden"] == 0
    assert tests["iriw"]["forbidden"] == 0
    assert rec["metrics"]["atomic_add"]["match"] is True
    dirty = _load("memory_model.json")
    dirty["tests"]["mp"]["histogram"]["flag1_data0"] = 3
    dirty["atomic_add"]["final"] = 1
    scored = memory_model.score_fixture(dirty)
    assert scored["metrics"]["tests"]["mp"]["forbidden"] == 3
    assert scored["metrics"]["tests"]["mp"]["observed_forbidden"] is True
    assert scored["metrics"]["atomic_add"]["match"] is False
    assert scored["status"] == "ok"


def test_scheduler_registers_and_orders_gpu_probe_families(tmp_path):
    import gpu_probes.scheduler as sched
    sched.register_with_scheduler()
    assert "gpu-probes" in bs.REGISTERED_CATALOGS
    cells = bs.REGISTERED_CATALOGS["gpu-probes"]()
    families = {c["family"] for c in cells}
    assert families == set(FAMILIES)
    out = tmp_path / "gpu-probes-run"
    summary = bs.run_battery(
        out_dir=str(out), dry_run=True, catalog="gpu-probes", seed=1,
        sentinel_every=100, job_id="gpu-probes-job")
    assert summary["n_cells"] == len(cells)
    rows = [json.loads(line) for line in
            (out / "results.jsonl").read_text().splitlines() if line]
    cell_rows = [r for r in rows if r.get("kind") == "cell"]
    assert cell_rows
    for row in cell_rows:
        assert row["status"] in bs.RESULT_STATUSES
        assert row["status"] != "BLOCKED"
        for key in ("device", "driver", "rocm", "clang", "shape", "date"):
            assert key in row["boundary"]
    plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    assert plan["n_cells"] == len(cells)


def test_planned_ai_catalog_size_unchanged():
    cells = bs.planned_catalog()
    registry = bs.dtype_registry.load_registry()
    filt = bs.planned_catalog_filter_report(registry)
    unfiltered = (len(registry["types"]) * len(bs.PROBE_FAMILIES)
                  * len(bs.DEFAULT_SIZES) * len(bs.DEFAULT_LAYOUTS))
    assert unfiltered == 10976
    assert filt["cells_before"] == unfiltered
    assert len(cells) == filt["cells_after"]
    assert len(cells) == (
        unfiltered - filt["cells_removed"] - filt["layout_duplicates_removed"])


def test_report_card_graphics_section_unverified_without_live_records():
    report = report_card.build_report(
        "gfx1201", root=ROOT, fixtures=str(FIXTURE_ADAPTERS))
    rows = {r["id"]: r for r in report["rows"]}
    assert rows["codec_av1_decode"]["measured"] is None
    assert rows["codec_av1_decode"]["verdict"] == "UNVERIFIED"
    assert rows["gfx_raster_mpix_s"]["measured"] is None
    assert rows["gfx_raster_mpix_s"]["verdict"] == "UNVERIFIED"
    assert rows["frame_p99_ms"]["verdict"] == "UNVERIFIED"
    assert rows["fp64_max_ulp"]["verdict"] == "UNVERIFIED"
    md = report_card.render_markdown(report)
    html = report_card.render_html(report)
    assert "Placeholder section" not in md
    assert "Placeholder: media measurement" not in md
    assert "Phase 6 GPU probe records" in md
    assert "UNVERIFIED" in md and "UNVERIFIED" in html
    for row in report["rows"]:
        assert row["verdict"] != "BLOCKED"
    # Fixture stand-in numbers must not leak onto the default card.
    assert "1000.0" not in md or rows["gfx_raster_mpix_s"]["measured"] is None


def test_report_card_fills_from_records_when_allowed():
    spec = report_card.resolve_sku("gfx1201", ROOT)
    standin = _load("records-live-standin.json")
    raw_rows = apply_report_card_rows(
        [], spec, root=ROOT, records=standin, allow_fixture=True)
    by_id = {r["id"]: r for r in raw_rows}
    assert by_id["codec_h264_decode"]["measured"] == "yes"
    assert by_id["codec_av1_encode"]["measured"] == "no"
    assert by_id["gfx_raster_mpix_s"]["measured"] == 1000.0
    # Default path refuses fixture records.
    refused = apply_report_card_rows([], spec, root=ROOT, records=standin)
    refused_ids = {r["id"]: r for r in refused}
    assert refused_ids["gfx_raster_mpix_s"]["measured"] is None


def test_cli_lists_live_commands_and_scores_fixture():
    proc = subprocess.run(
        [sys.executable, "-m", "gpu_probes", "list"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    for name in FAMILIES:
        assert name in proc.stdout
        assert LIVE_COMMANDS[name] in proc.stdout
    proc2 = subprocess.run(
        [sys.executable, str(ROOT / "anychip_cli.py"), "gpu-probes", "list"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc2.returncode == 0, proc2.stderr
    scored = subprocess.run(
        [sys.executable, "-m", "gpu_probes", "score",
         "--family", "fp64_math",
         "--fixture", str(FIX / "fp64_math.json")],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert scored.returncode == 0, scored.stderr
    rec = json.loads(scored.stdout)
    assert rec["fixture"] is True
    assert rec["metrics"]["fp64_gflops"] == 12.5


def test_live_video_probe_records_wall_or_listing_without_inventing():
    from gpu_probes.live_run import live_video_codec
    rec = live_video_codec("gfx1201", "rx-9070-xt")
    assert rec["status"] in ("ok", "wall")
    assert rec["status"] != "BLOCKED"
    assert rec.get("fixture") is not True
    # Quality fields stay null unless a real encode ran.
    if rec["status"] == "ok":
        quality = rec["metrics"]["quality"]
        assert quality["hevc"]["vmaf"] is None
        assert quality["av1"]["vmaf"] is None
        # ffmpeg *_vaapi names compiled in without vainfo are not hardware.
        if not (rec.get("metrics") or {}).get("codecs"):
            return
        vainfo_missing = True
        for row in rec["metrics"]["codecs"].values():
            if row.get("path", {}).get("vaapi_entrypoint"):
                vainfo_missing = False
        if vainfo_missing:
            for row in rec["metrics"]["codecs"].values():
                assert row["measured"] is None


def test_ffmpeg_codec_name_without_vainfo_is_not_hardware():
    payload = {
        "fixture": True,
        "label": "FIXTURE DATA - not a real measurement.",
        "ffmpeg_hwaccels": "Hardware acceleration methods:\nvaapi\n",
        "ffmpeg_encoders": " V..... av1_vaapi            AV1 (VAAPI)\n",
        "ffmpeg_decoders": " V..... av1_vaapi            AV1 (VAAPI)\n",
        "vainfo": "",
        "device": "fixture-gfx1201",
        "date": "2027-01-01",
        "shape": "codec-census",
    }
    rec = video_codec.score_fixture(payload)
    assert rec["metrics"]["codecs"]["av1_encode"]["measured"] is None
    assert rec["metrics"]["codecs"]["av1_encode"]["path"]["ffmpeg_hw_codec"] is True
    assert rec["metrics"]["codecs"]["av1_encode"]["path"]["hardware"] is False


def test_live_docs_name_9070xt_commands():
    text = (ROOT / "gpu_probes" / "LIVE.md").read_text(encoding="utf-8")
    assert "gfx1201" in text
    assert "vainfo" in text
    assert "hevc_vaapi" in text
    assert "av1_vaapi" in text
    assert "AMF" in text
    assert "p50" in text and "p99.9" in text
    for family in FAMILIES:
        assert family in text
