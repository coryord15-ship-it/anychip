"""Box-path configuration for the gfx1010 verification runner."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNNER = ROOT / "gfx1010-runner"
sys.path.insert(0, str(RUNNER))
import box_paths  # noqa: E402


def test_defaults_are_historical_box_paths():
    paths = box_paths.resolve_paths(cli={}, environ={}, config_path=None)
    home = os.path.expanduser("~")
    assert paths["probe_fp16"] == os.path.join(home, "stage9-proof/probe_fp16.cpp")
    assert paths["hipblaslt_install"] == os.path.join(home, "hipblaslt-gfx1010-install")


def test_env_overrides_defaults():
    env = {
        "ANYCHIP_PROBE_FP16": "/opt/probes/probe_fp16.cpp",
        "ANYCHIP_HIPBLASLT_GFX1010_INSTALL": "/opt/hipblaslt-gfx1010",
    }
    paths = box_paths.resolve_paths(cli={}, environ=env)
    assert paths["probe_fp16"] == "/opt/probes/probe_fp16.cpp"
    assert paths["hipblaslt_install"] == "/opt/hipblaslt-gfx1010"


def test_cli_overrides_env_and_config(tmp_path):
    cfg = tmp_path / "paths.json"
    cfg.write_text(json.dumps({
        "probe_fp16": "/from/config/probe_fp16.cpp",
        "hipblaslt_install": "/from/config/install",
    }))
    env = {
        "ANYCHIP_PROBE_FP16": "/from/env/probe_fp16.cpp",
        "ANYCHIP_HIPBLASLT_GFX1010_INSTALL": "/from/env/install",
    }
    paths = box_paths.resolve_paths(
        cli={"probe_fp16": "/from/cli/probe_fp16.cpp",
             "hipblaslt_install": "/from/cli/install"},
        environ=env,
        config_path=str(cfg),
    )
    assert paths["probe_fp16"] == "/from/cli/probe_fp16.cpp"
    assert paths["hipblaslt_install"] == "/from/cli/install"


def test_config_file_used_when_cli_and_env_absent(tmp_path):
    cfg = tmp_path / "paths.json"
    cfg.write_text(json.dumps({
        "probe_fp16": "/from/config/probe_fp16.cpp",
        "hipblaslt_install": "/from/config/install",
    }))
    paths = box_paths.resolve_paths(cli={}, environ={}, config_path=str(cfg))
    assert paths["probe_fp16"] == "/from/config/probe_fp16.cpp"
    assert paths["hipblaslt_install"] == "/from/config/install"


def test_runner_job_reads_env_overrides():
    text = (RUNNER / "runner_job.py").read_text()
    template = (RUNNER / "runner_job_template.py").read_text()
    for blob in (text, template):
        assert "ANYCHIP_PROBE_FP16" in blob
        assert "ANYCHIP_HIPBLASLT_GFX1010_INSTALL" in blob
        assert "~/stage9-proof/probe_fp16.cpp" in blob  # default remains
        assert "~/hipblaslt-gfx1010-install" in blob
        # Hardcoded compile/stage commands must use the variables.
        assert "{Q_PROBE_FP16}" in blob
        assert "{Q_HIPBLASLT_INSTALL}" in blob


def test_probe_source_is_documented_missing_not_invented():
    missing = (RUNNER / "PROBE-FP16-MISSING.md").read_text()
    assert "cannot be reconstructed" in missing
    assert "ID_A_lo" in missing
    invented = RUNNER / "probe_fp16.cpp"
    assert not invented.exists()
