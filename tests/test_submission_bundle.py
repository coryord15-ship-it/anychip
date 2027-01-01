"""Bundle parser and path derivation, including malicious inputs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from chip_layout.submission import (  # noqa: E402
    BundleError,
    derive_record_path,
    parse_bundle_bytes,
)


def test_parse_json_object():
    data = parse_bundle_bytes(b'{"schema": "anychip.submission.v1"}')
    assert data["schema"] == "anychip.submission.v1"


def test_refuse_non_json_and_python():
    with pytest.raises(BundleError):
        parse_bundle_bytes(b"print('pwn')")
    with pytest.raises(BundleError):
        parse_bundle_bytes(b"#!/bin/sh\necho hi\n")
    with pytest.raises(BundleError):
        parse_bundle_bytes(b"")


def test_refuse_oversize():
    blob = b'{"a": "' + (b"x" * 2_000_000) + b'"}'
    with pytest.raises(BundleError):
        parse_bundle_bytes(blob)


def test_derive_path_from_identity_ignores_contributor_path():
    bundle = {
        "inventory_identity": {
            "vendor": "amd",
            "arch": "gfx1201",
            "stable_id": "pci:0000:03:00.0:1002:744c",
            "pci": "0000:03:00.0",
            "vendor_id": "1002",
            "device_id": "744c",
            "class": "dgpu",
        },
        "path": "chips/amd/gfx1201/records/pci_0000_03_00.0_1002_744c",
    }
    derived = derive_record_path(bundle)
    assert derived["path"] == (
        "chips/amd/gfx1201/records/pci_0000_03_00.0_1002_744c")
    assert derived["chip_id"] == "gfx1201"


def test_reject_path_traversal():
    bundle = {
        "inventory_identity": {
            "vendor": "amd",
            "arch": "gfx1201",
            "stable_id": "pci:0000:03:00.0:1002:744c",
            "class": "dgpu",
        },
        "path": "../../etc/passwd",
    }
    with pytest.raises(BundleError):
        derive_record_path(bundle)
    bundle2 = {
        "vendor": "amd",
        "chip_id": "../gfx1201",
        "unit_id": "unit",
        "inventory_identity": {},
    }
    with pytest.raises(BundleError):
        derive_record_path(bundle2)


def test_reject_absolute_and_backslash():
    bundle = {
        "inventory_identity": {
            "vendor": "amd",
            "arch": "gfx1010",
            "stable_id": "pci:0000:04:00.0:1002:731f",
            "class": "dgpu",
        },
        "dest": "/tmp/evil",
    }
    with pytest.raises(BundleError):
        derive_record_path(bundle)
