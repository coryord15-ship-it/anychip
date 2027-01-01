"""Common vendor-adapter interface and result records.

Every adapter answers the same questions: which devices are here, who
they are, what the sensors read, whether a probe compiles and runs, and
which ISA/instructions are available. An unavailable path is a recorded
wall, never an exception and never a BLOCKED status.
"""
from __future__ import annotations

import os
import platform
import subprocess
import sys
from datetime import datetime, timezone

STATUSES = ("ok", "wall")
INTERFACE_METHODS = (
    "enumerate_devices",
    "read_identity",
    "read_sensors",
    "compile_and_run_probe",
    "list_isa",
)


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_date():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def boundary(*, device=None, adapter=None, vendor=None, driver=None,
             firmware=None, rocm=None, clang=None, vulkan=None,
             extra=None):
    """Boundary fields every result record carries where applicable."""
    rec = {
        "device": device,
        "adapter": adapter,
        "vendor": vendor,
        "driver": driver,
        "firmware": firmware,
        "rocm": rocm,
        "clang": clang,
        "vulkan": vulkan,
        "platform": sys.platform,
        "date": utc_date(),
        "timestamp": utc_now(),
    }
    if extra:
        rec.update(extra)
    return rec


def wall_result(*, adapter, reason, device=None, vendor=None, path=None,
                extra_boundary=None):
    """A recorded unavailable path. Status is wall, never BLOCKED."""
    return {
        "status": "wall",
        "adapter": adapter,
        "vendor": vendor,
        "device_id": device,
        "reason": reason,
        "path": path,
        "evidence": reason,
        "boundary": boundary(
            device=device, adapter=adapter, vendor=vendor,
            extra=extra_boundary,
        ),
    }


def ok_result(*, adapter, payload, device=None, vendor=None,
              evidence="", extra_boundary=None):
    rec = {
        "status": "ok",
        "adapter": adapter,
        "vendor": vendor,
        "device_id": device,
        "evidence": evidence,
        "boundary": boundary(
            device=device, adapter=adapter, vendor=vendor,
            extra=extra_boundary,
        ),
    }
    rec.update(payload)
    return rec


def run_cmd(argv, timeout=30, env=None):
    """Run a command; return (rc, stdout, stderr). Never raises."""
    try:
        proc = subprocess.run(
            argv, capture_output=True, text=True, timeout=timeout, env=env,
        )
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except FileNotFoundError:
        return 127, "", f"not found: {argv[0] if argv else '?'}"
    except subprocess.TimeoutExpired:
        return 124, "", f"timeout after {timeout}s"
    except OSError as exc:
        return -1, "", str(exc)


def which(name):
    from shutil import which as _which
    return _which(name)


def read_text(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return None


def host_os():
    return {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python": platform.python_version(),
    }


class Adapter:
    """Vendor adapter contract. Subclasses implement the five methods."""

    name = "base"
    vendor = None
    implemented = True

    def enumerate_devices(self):
        raise NotImplementedError

    def read_identity(self, device_id):
        raise NotImplementedError

    def read_sensors(self, device_id):
        raise NotImplementedError

    def compile_and_run_probe(self, device_id, probe=None):
        raise NotImplementedError

    def list_isa(self, device_id):
        raise NotImplementedError

    def adapter_wall(self, reason, device_id=None, path=None):
        return wall_result(
            adapter=self.name, reason=reason, device=device_id,
            vendor=self.vendor, path=path,
        )

    def find_device(self, device_id):
        listing = self.enumerate_devices()
        for dev in listing.get("devices") or []:
            if dev.get("id") == device_id or dev.get("arch") == device_id:
                return dev
        return None
