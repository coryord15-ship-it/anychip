#!/usr/bin/env python3
"""Configurable box paths for the gfx1010 verification runner.

Defaults are the historical Linux-box locations. Override with CLI
flags, environment variables, or a JSON config file (CLI wins, then
env, then config, then defaults). Tools never prompt.
"""
from __future__ import annotations

import json
import os

DEFAULTS = {
    "probe_fp16": "~/stage9-proof/probe_fp16.cpp",
    "hipblaslt_install": "~/hipblaslt-gfx1010-install",
    "lib_proof12": "~/stage12-work/lib-proof12",
    "stage3_probe": "~/stage3/probe/probe.cpp",
}

ENV_NAMES = {
    "probe_fp16": "ANYCHIP_PROBE_FP16",
    "hipblaslt_install": "ANYCHIP_HIPBLASLT_GFX1010_INSTALL",
    "lib_proof12": "ANYCHIP_LIB_PROOF12",
    "stage3_probe": "ANYCHIP_STAGE3_PROBE",
}

CONFIG_ENV = "ANYCHIP_GFX1010_RUNNER_CONFIG"


def _expand(path):
    return os.path.expanduser(path) if path else path


def load_config_file(path):
    if not path:
        return {}
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError("gfx1010 runner config must be a JSON object")
    return data


def resolve_paths(*, cli=None, environ=None, config_path=None):
    """Return expanded paths for the gfx1010 runner.

    cli: optional dict of overrides using DEFAULTS keys.
    """
    environ = os.environ if environ is None else environ
    cli = cli or {}
    cfg_path = config_path or environ.get(CONFIG_ENV) or ""
    file_cfg = load_config_file(cfg_path) if cfg_path else {}
    out = {}
    for key, default in DEFAULTS.items():
        if cli.get(key):
            value = cli[key]
        elif environ.get(ENV_NAMES[key]):
            value = environ[ENV_NAMES[key]]
        elif file_cfg.get(key):
            value = file_cfg[key]
        else:
            value = default
        out[key] = _expand(value)
    return out


def environ_exports(paths):
    """Env assignments the box job can inherit after submit."""
    lines = []
    for key, env_name in ENV_NAMES.items():
        lines.append(f"os.environ[{env_name!r}] = {paths[key]!r}")
    return "import os\n" + "\n".join(lines) + "\n"
