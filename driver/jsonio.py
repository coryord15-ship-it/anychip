"""Stable --json helpers for CLI fallback."""
from __future__ import annotations

import json
import sys

from driver.metadata import stamp_record
from driver.redact import redact_secrets


def dumps(obj):
    return json.dumps(redact_secrets(obj), indent=2, sort_keys=True, default=str)


def print_json(obj, *, agent_name=None, agent_version=None, stamp=False):
    payload = redact_secrets(obj)
    if stamp and isinstance(payload, dict):
        payload = stamp_record(
            payload, agent_name=agent_name, agent_version=agent_version)
    sys.stdout.write(dumps(payload) + "\n")
    return payload
