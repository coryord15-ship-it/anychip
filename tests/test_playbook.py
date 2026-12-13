"""Tests for playbook.py - each rule is tested against the REAL error
text from the night it was learned."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import playbook

STAGE_B = ('CMake Error at cmake/tensilelite_supported_architectures.cmake:102 (message):\n'
           '  Unsupported GPU target: gfx1010\n\n  Supported targets are:\n  gfx908;gfx1201')
STAGE_C = ('Could not find a package configuration file provided by "hip" with any of\n'
           '  the following names:\n\n    hipConfig.cmake\n    hip-config.cmake')
STAGE_D = ('The CMAKE_Fortran_COMPILER:\n\n    gfortran\n\n  is not a full path and was not '
           'found in the PATH.')
STAGE_E = ('CMake Error at /usr/share/cmake-3.28/Modules/FindPackageHandleStandardArgs.cmake:230 (message):\n'
           '  Could NOT find BLIS (missing: BLIS_LIB BLIS_INCLUDE_DIR)')


def test_each_real_error_matches_its_rule():
    assert playbook.diagnose(STAGE_B)[0]["rule"] == "unsupported-gpu-target"
    assert playbook.diagnose(STAGE_C)[0]["rule"] == "hip-package-not-found"
    assert playbook.diagnose(STAGE_D)[0]["fix"]["package"] == "gfortran"
    assert playbook.diagnose(STAGE_E)[0]["fix"]["package"] == "libblis-dev"


def test_fortran_pattern_matches_the_real_layout():
    hits = playbook.diagnose(STAGE_D)
    assert hits and hits[0]["rule"] == "fortran-missing"


STAGE4 = ('TypeError: FMA_F16_HPA_MAD_MIX.__call__() takes 4 positional arguments '
          'but 6 were given')


def test_stage4_mac_signature_drift_matches():
    hits = playbook.diagnose(STAGE4)
    assert hits and hits[0]["rule"] == "tensilelite-mac-signature-drift"
    assert "addInst" in hits[0]["fix"]["what"]  # the ported wall rides along
    assert "PORTED in stage 5" in hits[0]["fix"]["what"]


STAGE5 = ("    self.vgprPool.checkIn(self.vgprs.coord0)\n"
          "TypeError: checkIn(): incompatible function arguments. The following "
          "argument types are supported:\n    1. checkIn(self, start: int) -> None")


def test_stage5_gsu_checkin_drift_matches():
    hits = playbook.diagnose(STAGE5)
    assert hits and hits[0]["rule"] == "tensilelite-gsu-checkin-drift"
    # Stage 7 (Dec 12, 2026): the writer fix landed - kind updated from
    # "stop-and-report" to the applied worktree patch (guard the -1 sentinel).
    assert hits[0]["fix"]["kind"] == "patch-worktree"


STAGE8 = ("ERROR: negative regIdx detected!\n"
          "  regContainer: v-1\n"
          "  instruction:  v_sub_nc_u32 v9, v-1, s8\n"
          "Tensile::WARNING: Failed to generate assembly source code for "
          "Cijk_Alik_Bljk_HSS_BH_Bias_HA_S_SAV_UserArgs_MT16x16x8: GPR index "
          "out of range (negative regIdx)")


def test_stage8_valu_sourceswap_storevgprs_gap_matches():
    hits = playbook.diagnose(STAGE8)
    assert hits and hits[0]["rule"] == "tensilelite-valu-sourceswap-storevgprs-gap"
    # Stage 8 (Dec 12, 2026): traced to a missing component (find -> None for
    # VALU+SourceSwap); the fix is a decision, not a patch - stop-and-report.
    assert hits[0]["fix"]["kind"] == "stop-and-report"


def test_unknown_wall_matches_nothing():
    assert playbook.diagnose("CMake Error: something nobody has seen before") == []
    assert playbook.diagnose("-- Configuring done\n-- Build files written") == []


def test_rules_carry_provenance():
    for rule in playbook.RULES:
        assert "Dec" in rule["learned"] and rule["fix"]["what"]
