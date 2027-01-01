"""Phase 11 AI-box adapters, families, fixtures, and report cards.

FIXTURE DATA only. No invented live measurements.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import anychip_cli  # noqa: E402
import battery_scheduler as bs  # noqa: E402
import report_card  # noqa: E402
from adapters.cuda import CudaAdapter, parse_nvidia_smi_csv  # noqa: E402
from adapters.metal import (  # noqa: E402
    MetalAdapter,
    apple_identity_keys,
    parse_ioreg,
    parse_metal_features,
    parse_mlx,
    parse_powermetrics,
    parse_sysctl,
    parse_system_profiler_json,
)
from adapters.base import STATUSES  # noqa: E402
from ai_boxes.families import FAMILIES  # noqa: E402
from ai_boxes.harness import load_fixture, run_harness  # noqa: E402
from ai_boxes.report import report_card as aibox_card  # noqa: E402
from ai_boxes.scheduler import ai_box_cells, cell_counts  # noqa: E402
from inventory.collect import collect_inventory  # noqa: E402
from inventory.families import families_for  # noqa: E402

FIX = ROOT / "tests" / "fixtures"
METAL_FIX = FIX / "metal" / "apple-m4-max.json"
CUDA_FIX = FIX / "adapters" / "cuda-dgx-spark.json"
HALO = FIX / "inventory" / "strix-halo.json"
SPARK = FIX / "inventory" / "dgx-spark.json"
APPLE = FIX / "inventory" / "apple-silicon.json"


def _assert_record(rec):
    assert rec["status"] in STATUSES
    assert rec["status"] != "BLOCKED"
    assert "BLOCKED" not in json.dumps(rec)
    assert "boundary" in rec


def test_twelve_families_registered():
    assert len(FAMILIES) == 12
    cells = ai_box_cells()
    assert cells
    assert {c["family"] for c in cells} == set(FAMILIES)
    assert all(c["verification"] == "UNVERIFIED" for c in cells)
    assert "BLOCKED" not in json.dumps(cells)


def test_fixture_harnesses_labelled_and_cpu_testable():
    readme = (FIX / "ai_boxes" / "README.md").read_text(encoding="utf-8")
    assert "FIXTURE DATA" in readme
    for family in FAMILIES:
        payload = load_fixture(family)
        assert payload["fixture"] is True
        rec = run_harness(family, box="strix-halo")
        assert rec["verification"] == "UNVERIFIED"
        assert rec["metrics"] == {}
        assert rec["kernel_metrics"] == {}
        assert rec["workload_metrics"] == {}
        assert "FIXTURE DATA" in (rec.get("label") or "")
        assert rec["status"] in ("ok", "wall")
        assert rec["counting_basis_id"] == "tops_v1"
        assert "BLOCKED" not in json.dumps(rec)


def test_prefill_and_decode_stay_separate():
    rec = run_harness("prefill_vs_decode", box="dgx-spark")
    cpu = rec["cpu_reference"]
    assert cpu["reported_separately"] is True
    assert "prefill" in cpu and "decode" in cpu
    card = aibox_card("dgx-spark")
    fam = [f for f in card["families"] if f["family"] == "prefill_vs_decode"][0]
    ids = {r["id"] for r in fam["rows"]}
    assert "prefill_tok_s" in ids and "decode_tok_s" in ids


def test_kernel_tops_never_share_tok_s_column():
    card = aibox_card("strix-halo")
    fam = [f for f in card["families"] if f["family"] == "bandwidth_roofline"][0]
    kinds = {r["id"]: r.get("kind") for r in fam["rows"]}
    assert kinds["kernel_peak_tops"] == "kernel_microbench"
    assert kinds["decode_pct_bandwidth_bound"] == "workload"
    kernel_rows = [r for r in fam["rows"] if r.get("kind") == "kernel_microbench"]
    workload_rows = [r for r in fam["rows"] if r.get("kind") == "workload"]
    assert kernel_rows and workload_rows
    assert all(r.get("unit") != "tok/s" for r in kernel_rows)
    assert all(r.get("unit") not in ("TOPS", "TFLOPS") for r in workload_rows)
    assert "BLOCKED" not in json.dumps(fam)


def test_metal_adapter_fake_fixture():
    adapter = MetalAdapter(fixtures=str(METAL_FIX))
    listing = adapter.enumerate_devices()
    _assert_record(listing)
    assert listing["devices"]
    dev = listing["devices"][0]
    assert dev["unified_memory"] is True
    assert dev["soc_unified"] is True
    ident = adapter.read_identity(dev["id"])
    _assert_record(ident)
    assert ident["status"] == "ok"
    keys = ident["identity"]["apple_keys"]
    assert keys["hw_model"] == "Mac16,5"
    assert keys["chip_brand"] == "Apple M4 Max"
    assert keys["ioreg_gpu_cores"] == 40
    assert keys["ane_presence"] is True
    assert keys["metal_gpu_family"] == "apple9"
    sensors = adapter.read_sensors(dev["id"])
    _assert_record(sensors)
    assert sensors.get("fixture") is True
    assert "FIXTURE DATA" in (sensors.get("label") or "")
    probe = adapter.compile_and_run_probe(dev["id"])
    _assert_record(probe)
    assert probe["status"] == "wall"
    isa = adapter.list_isa(dev["id"])
    _assert_record(isa)
    assert isa["status"] == "ok"
    assert "apple9" in isa["isa"]


def test_metal_parsers_read_fixture_slots():
    data = json.loads(METAL_FIX.read_text(encoding="utf-8"))
    sysctl = parse_sysctl(data["sysctl_text"])
    assert sysctl["hw.model"] == "Mac16,5"
    profiler = parse_system_profiler_json(data["system_profiler"])
    assert profiler["chip_brand"] == "Apple M4 Max"
    ioreg = parse_ioreg(data["ioreg_text"])
    assert ioreg["ioreg_gpu_cores"] == 40
    assert ioreg["ane_presence"] is True
    metal = parse_metal_features(data["metal"])
    assert metal["metal_gpu_family"] == "apple9"
    mlx = parse_mlx(data["mlx"])
    assert mlx["available"] is True
    power = parse_powermetrics(data["powermetrics_text"])
    assert power["cpu_power_mw"] is None
    keys = apple_identity_keys({
        "hw_model": "Mac16,5",
        "chip_brand": "Apple M4 Max",
        "ioreg_gpu_cores": 40,
        "ane_presence": True,
        "metal_gpu_family": "apple9",
    })
    assert set(keys) == {
        "hw_model", "chip_brand", "ioreg_gpu_cores",
        "ane_presence", "metal_gpu_family",
    }


def test_cuda_adapter_fake_fixture_marks_unified():
    adapter = CudaAdapter(fixtures=str(CUDA_FIX))
    listing = adapter.enumerate_devices()
    _assert_record(listing)
    assert listing["devices"]
    dev = listing["devices"][0]
    assert dev["unified_memory"] is True
    assert dev["kind"] == "soc-unified"
    ident = adapter.read_identity(dev["id"])
    assert ident["status"] == "ok"
    probe = adapter.compile_and_run_probe(dev["id"])
    assert probe["status"] == "wall"
    rows = parse_nvidia_smi_csv(
        json.loads(CUDA_FIX.read_text(encoding="utf-8"))["nvidia_smi"])
    assert rows[0]["name"] == "NVIDIA GB10"


def test_inventory_boxes_are_soc_unified():
    for path in (HALO, SPARK, APPLE):
        report = collect_inventory(fixtures=str(path))
        classes = {d["class"] for d in report["devices"]}
        assert "soc-unified" in classes
        soc = [d for d in report["devices"] if d["class"] == "soc-unified"][0]
        fams = families_for(soc)
        for family in FAMILIES:
            assert family in fams
        assert "BLOCKED" not in json.dumps(report)
        assert soc["counting_basis_id"] == "tops_v1"


def test_scheduler_dry_run_shows_families(tmp_path):
    import ai_boxes  # noqa: F401
    rc = bs.main([
        "--dry-run", "--catalog", "ai-boxes", "--plan-only",
        "--out", str(tmp_path),
    ])
    assert rc == 0
    plan = json.loads((tmp_path / "ai-boxes-axis.json").read_text(encoding="utf-8"))
    counts = cell_counts()
    assert plan["n_cells"] == counts["n_cells"]
    assert set(plan["per_family"]) == set(FAMILIES)
    rc = bs.main([
        "--dry-run", "--catalog", "ai-boxes",
        "--out", str(tmp_path / "run"), "--seed", "1",
        "--stop-after", "6", "--job-id", "aibox-dry",
    ])
    assert rc == 0


def test_report_cards_unverified_from_fixture(tmp_path):
    rc = anychip_cli.main([
        "ai-boxes", "report", "--box", "all", "--out", str(tmp_path),
    ])
    assert rc == 0
    for box in ("strix-halo", "dgx-spark", "apple-m4-max"):
        md = (tmp_path / f"{box}.md").read_text(encoding="utf-8")
        assert "UNVERIFIED" in md
        assert "FIXTURE DATA" in md
        assert "UNVERIFIED" in md
        card = aibox_card(box)
        assert card["verdict"] == "UNVERIFIED"
        assert all(f["verdict"] == "UNVERIFIED" for f in card["families"])
        assert all(r["verdict"] == "UNVERIFIED" for r in card["claimed"])
    report = report_card.build_report("strix-halo", root=ROOT)
    assert report["sku_id"] == "strix-halo"
    assert all(r["verdict"] == "UNVERIFIED" for r in report["rows"])
    md = report_card.render_markdown(report)
    assert "UNVERIFIED" in md
    rc = anychip_cli.main([
        "report", "--system", "--inventory-fixtures", str(HALO),
        "--out", str(tmp_path / "sys"),
    ])
    assert rc == 0
    system = (tmp_path / "sys" / "system.md").read_text(encoding="utf-8")
    assert "Phase 11 AI-box" in system
    assert "soc-unified" in system


def test_specs_sourced_or_noted():
    index = report_card.load_index(ROOT)
    for sku in ("strix-halo", "dgx-spark", "apple-m4-max"):
        spec = json.loads(
            (ROOT / "specs" / index["skus"][sku]["file"]).read_text(encoding="utf-8"))
        problems = report_card.validate_spec(spec)
        assert problems == [], (sku, problems)


def test_community_path_and_live_docs(capsys):
    rc = anychip_cli.main(["ai-boxes", "community"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Phase 10" in out
    assert "anychip export --sign" in out
    live = (ROOT / "ai_boxes" / "LIVE.md").read_text(encoding="utf-8")
    assert "strix-halo" in live
    assert "dgx-spark" in live
    assert "apple-m4-max" in live
    assert "ROCm" in live and "Vulkan" in live
    assert "MLX" in live


def test_module_cli_list():
    proc = subprocess.run(
        [sys.executable, "-m", "ai_boxes", "list"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    assert "unified_memory" in proc.stdout
    assert "npu_reality" in proc.stdout
