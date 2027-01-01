"""Driver metadata stamped on every Phase 14 record."""
from __future__ import annotations

import os
from datetime import datetime, timezone

try:
    from importlib.metadata import PackageNotFoundError, version as pkg_version
except ImportError:  # pragma: no cover - py3.10 has importlib.metadata
    PackageNotFoundError = Exception  # type: ignore
    pkg_version = None  # type: ignore


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def anychip_version():
    if pkg_version is not None:
        try:
            return pkg_version("anychip")
        except PackageNotFoundError:
            pass
    return "0.1.0"


ANYCHIP_VERSION = anychip_version()


def declared_agent(agent_name=None, agent_version=None):
    name = agent_name or os.environ.get("ANYCHIP_AGENT_NAME") or "unspecified"
    ver = agent_version or os.environ.get("ANYCHIP_AGENT_VERSION") or "unspecified"
    return str(name), str(ver)


def driver_stamp(*, agent_name=None, agent_version=None, timestamp=None):
    name, ver = declared_agent(agent_name, agent_version)
    return {
        "agent_name": name,
        "agent_version": ver,
        "anychip_version": anychip_version(),
        "timestamp": timestamp or utc_now(),
    }


def stamp_record(record, *, agent_name=None, agent_version=None):
    """Attach driver metadata. Does not invent measured numbers."""
    if not isinstance(record, dict):
        return record
    out = dict(record)
    out["driver"] = driver_stamp(
        agent_name=agent_name, agent_version=agent_version)
    return out
