"""Tests for conductor.py - the point-it-at-a-card orchestrator."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import conductor

SPEC = {"bw_gbs": 448.0, "ic_mb": 4.0,
        "peaks_tf": {"fp16": 19.5, "bf16": 19.5, "fp8": 39.0,
                     "int8": 39.0, "fp32": 9.75, "tf32": 9.75}}
HEALTHY = {"name": "RX 9070 XT", "target": "gfx1201", "spec": SPEC,
           "libraries": {"hipblaslt": "present", "rocblas": "present"}}
XT5700 = {"name": "RX 5700 XT", "target": "gfx1010", "spec": SPEC,
          "libraries": {"hipblaslt": "absent", "rocblas": "present"}}


def test_healthy_card_needs_no_build():
    stages = conductor.decide(HEALTHY)
    kinds = [s["stage"] for s in stages]
    assert kinds[0] == "survey" and kinds[1] == "watch"
    assert "build" not in kinds
    assert kinds[-1] == "report"
    assert sum(1 for s in stages if s["stage"] == "probe") == 2


def test_absent_library_stages_a_build_and_a_probe():
    stages = conductor.decide(XT5700)
    builds = [s for s in stages if s["stage"] == "build"]
    assert len(builds) == 1 and builds[0]["library"] == "hipblaslt"
    assert builds[0]["proven_pattern"] is False
    probes = [s["what"] for s in stages if s["stage"] == "probe"]
    assert any("rocblas" in p for p in probes)          # the path it has
    assert any("after its build verifies" in p for p in probes)
    # order: survey < watch < build < probes < report
    kinds = [s["stage"] for s in stages]
    assert kinds.index("build") < kinds.index("probe")


def test_narration_names_the_card_and_speaks_plainly():
    lines = conductor.narrate(XT5700, conductor.decide(XT5700))
    assert "RX 5700 XT" in lines[0] and "gfx1010" in lines[0]
    assert any("ABSENT" in l for l in lines)
    assert len(lines) == len(conductor.decide(XT5700)) + 1
