"""Tests for lib_build.py - the builder stage planner."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lib_build


def test_hipblaslt_gfx1010_plan_shape():
    plan = lib_build.plan_build("hipblaslt", "gfx1010")
    kinds = [s["kind"] for s in plan["steps"]]
    assert kinds == ["confirm-absence", "select-donor", "patch", "toolchain",
                     "build", "verify"]
    assert "TensileLibrary_lazy_gfx1010.dat" in plan["steps"][0]["what"]
    assert plan["proven_pattern"] is False  # donor unproven for this pair - said out loud
    assert "UNPROVEN" in plan["steps"][1]["what"]
    assert "SIDE prefix" in plan["steps"][4]["what"]


def test_proven_recipes_carry_their_donors():
    p = lib_build.plan_build("rocblas", "gfx1036")
    assert p["proven_pattern"] is True
    assert "navi21" in p["steps"][1]["what"]
    p2 = lib_build.plan_build("rocblas", "gfx1310")
    assert "staging LLVM" in p2["steps"][3]["what"]
    p3 = lib_build.plan_build("rocblas", "gfx1010")
    assert "navi10" in p3["steps"][1]["what"]


def test_verify_step_is_a_probe_not_a_file_glance():
    plan = lib_build.plan_build("rocblas", "gfx1010")
    assert "SGEMM" in plan["steps"][-1]["what"]


def test_unknown_library_gets_research_not_a_recipe():
    plan = lib_build.plan_build("miopen", "gfx1010")
    assert plan["proven_pattern"] is False
    assert plan["steps"][0]["kind"] == "research"
