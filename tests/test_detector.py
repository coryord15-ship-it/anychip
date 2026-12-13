"""Tests for detector.py - the profile-driven scan planner."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import detector
import gemm_predict

SPEC_1201 = {"name": "test-1201", "bw_gbs": 640.0, "ic_mb": 64.0,
             "peaks_tf": {"fp16": 194.0, "bf16": 194.0, "fp8": 389.0,
                          "int8": 389.0, "fp32": 48.7, "tf32": 48.7}}
SPEC_SMALL = {"name": "test-small", "bw_gbs": 320.0, "ic_mb": 16.0,
              "peaks_tf": {"fp16": 97.0, "bf16": 97.0, "fp8": 194.0,
                           "int8": 194.0, "fp32": 24.0, "tf32": 24.0}}


def test_card_from_spec_defaults():
    card = detector.card_from_spec(SPEC_1201)
    assert card["bw_gbs"] == 640.0 and card["peaks_tf"]["fp16"] == 194.0
    assert card["ic_bw_gbs"] == 1600.0  # default 2.5x DRAM bw
    assert card["in_bytes"]["fp16"] == 2


def test_predict_is_card_driven():
    big = detector.card_from_spec(SPEC_1201)
    small = detector.card_from_spec(SPEC_SMALL)
    roof_big = gemm_predict.predict(4096, 4096, 4096, card=big)["roof_tf"]
    roof_small = gemm_predict.predict(4096, 4096, 4096, card=small)["roof_tf"]
    assert roof_small < roof_big  # half the peak -> lower roofline
    # default card behavior unchanged
    assert gemm_predict.predict(1024, 2048, 2048)["roof_tf"] == 194.0


def test_coarse_grid_bounded_deterministic():
    card = detector.card_from_spec(SPEC_1201)
    g1, g2 = detector.coarse_grid(card), detector.coarse_grid(card)
    assert g1 == g2
    assert 40 <= len(g1) <= 160
    assert (1024, 2048, 2048) in g1  # tonight's worst shape is on the map
    for m, n, k in g1:
        assert all(detector.MIN_DIM <= d <= detector.MAX_DIM for d in (m, n, k))
        assert all(d % detector.STEP == 0 for d in (m, n, k))


def test_refine_zooms_only_on_the_dip():
    card = detector.card_from_spec(SPEC_1201)
    healthy_tf = 0.8 * gemm_predict.predict(2048, 4096, 4096, card=card)["roof_tf"]
    dip_roof = gemm_predict.predict(1024, 2048, 2048, card=card)["roof_tf"]
    measured = {(2048, 4096, 4096): healthy_tf,
                (1024, 2048, 2048): 0.2 * dip_roof}  # planted bad pick
    zoom = detector.refine(card, measured)
    assert zoom, "dip produced no zoom probes"
    # every zoom shape is a neighbor of the dip, none near the healthy shape
    for s in zoom:
        near_dip = any(abs(s[i] - (1024, 2048, 2048)[i]) <= (1024, 2048, 2048)[i] // 2
                       for i in range(3))
        assert near_dip, f"zoom wandered to {s}"
        assert s not in measured
    assert (768, 2048, 2048) in zoom or (512, 2048, 2048) in zoom


def test_refine_empty_when_all_healthy():
    card = detector.card_from_spec(SPEC_1201)
    measured = {}
    for s in [(2048, 4096, 4096), (1024, 2048, 2048)]:
        roof = gemm_predict.predict(*s, card=card)["roof_tf"]
        measured[s] = 0.8 * roof
    # (1024,2048,2048) at 0.8 of roof is inside the winner band -> healthy
    assert detector.refine(card, measured) == []


def test_plan_phases():
    card = detector.card_from_spec(SPEC_1201)
    assert detector.plan(card)["phase"] == "coarse"
    assert detector.plan(card, {(1024, 2048, 2048): 40.0})["phase"] == "refine"
