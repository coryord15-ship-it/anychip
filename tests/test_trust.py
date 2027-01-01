"""Phase 10 signed results, import round-trip, tamper, private mode.

Fixture files under tests/fixtures/trust/ are labelled FIXTURE DATA.
They are not measurements.
"""
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import anychip_cli  # noqa: E402
import report_card  # noqa: E402
from trust.bundle import import_bundle, validate_bundle  # noqa: E402
from trust.cli import main as trust_main  # noqa: E402
from trust.private import activate_private, redact_record  # noqa: E402
from trust.sign import generate_keypair, sign_bundle, verify_bundle, write_keypair  # noqa: E402
from unit_variation.common import hash_serial  # noqa: E402

FIX = ROOT / "tests" / "fixtures" / "trust"
FIXTURE_ADAPTERS = ROOT / "tests" / "fixtures" / "adapters" / "owner-roster.json"


def _load(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


class NetworkGuard:
    """Fail the test on any socket connect attempt."""

    def __init__(self):
        self.attempts = []
        self._connect = socket.socket.connect
        self._connect_ex = socket.socket.connect_ex
        self._create = socket.create_connection

    def _fail(self, *args, **kwargs):
        self.attempts.append((args, kwargs))
        raise AssertionError(f"network connect attempted: {args!r}")

    def __enter__(self):
        socket.socket.connect = self._fail
        socket.socket.connect_ex = self._fail
        socket.create_connection = self._fail
        return self

    def __exit__(self, exc_type, exc, tb):
        socket.socket.connect = self._connect
        socket.socket.connect_ex = self._connect_ex
        socket.create_connection = self._create
        return False


def test_fixture_files_are_labelled():
    readme = (FIX / "README.md").read_text(encoding="utf-8")
    assert "FIXTURE DATA" in readme
    for path in FIX.glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data.get("fixture") is True, path.name
        assert "FIXTURE DATA" in data.get("label", ""), path.name
        assert "BLOCKED" not in json.dumps(data)


def test_signing_docs_explain_ed25519_choice():
    text = (ROOT / "trust" / "SIGNING.md").read_text(encoding="utf-8")
    assert "Ed25519" in text
    assert "cryptography" in text
    assert "Sigstore" in text or "sigstore" in text.lower()
    assert "minisign" in text
    schema = json.loads((ROOT / "trust" / "schema.json").read_text())
    assert schema["properties"]["schema"]["const"] == "anychip.submission.v1"


def test_signed_export_import_round_trip(tmp_path):
    key_path = tmp_path / "key.json"
    bundle_path = tmp_path / "bundle.json"
    imported = tmp_path / "imported"
    write_keypair(key_path, generate_keypair())
    rc = trust_main([
        "export", "--sign", "--key", str(key_path),
        "--from-records", str(FIX / "records.json"),
        "--device", "gfx1201",
        "--bundle-id", "fixture-round-trip",
        "--out", str(bundle_path),
    ])
    assert rc == 0
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    assert bundle["schema"] == "anychip.submission.v1"
    assert bundle["signature"]["alg"] == "ed25519"
    assert bundle["environment_hash"].startswith("sha256:")
    assert bundle["result_hash"].startswith("sha256:")
    assert validate_bundle(bundle, require_signature=True) == []
    verified = verify_bundle(bundle)
    assert verified["ok"] is True, verified
    rc = trust_main(["verify", str(bundle_path)])
    assert rc == 0
    result = import_bundle(bundle, dest=imported)
    stored = json.loads(Path(result["path"]).read_text(encoding="utf-8"))
    assert stored["result_hash"] == bundle["result_hash"]
    assert stored["records"][0]["measured"] == 10.0
    assert stored["samples"][0]["serial_hash"].startswith("sha256:")
    assert "serial" not in stored["samples"][0]
    # Round-trip: imported records match the exported records.
    assert stored["records"] == bundle["records"]
    assert stored["samples"] == bundle["samples"]


def test_tamper_fails_verification(tmp_path):
    key_path = tmp_path / "key.json"
    bundle_path = tmp_path / "bundle.json"
    write_keypair(key_path, generate_keypair())
    assert trust_main([
        "export", "--sign", "--key", str(key_path),
        "--from-records", str(FIX / "records.json"),
        "--bundle-id", "fixture-tamper",
        "--out", str(bundle_path),
    ]) == 0
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    bundle["records"][0]["measured"] = 999.0
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(bundle), encoding="utf-8")
    verified = verify_bundle(bundle)
    assert verified["ok"] is False
    assert any("result_hash" in p or "mismatch" in p
               for p in verified["problems"])
    rc = trust_main(["verify", str(tampered)])
    assert rc != 0
    # Signature bytes tamper also fails.
    bundle2 = json.loads(bundle_path.read_text(encoding="utf-8"))
    bundle2["signature"]["value"] = bundle2["signature"]["value"][:-4] + "AAAA"
    verified2 = verify_bundle(bundle2)
    assert verified2["ok"] is False


def test_environment_hash_covers_stack_pin_and_tool(tmp_path):
    key_path = tmp_path / "key.json"
    bundle_path = tmp_path / "bundle.json"
    write_keypair(key_path, generate_keypair())
    trust_main([
        "export", "--sign", "--key", str(key_path),
        "--from-records", str(FIX / "records.json"),
        "--device", "gfx1201",
        "--out", str(bundle_path), "--json",
    ])
    # --json still writes --out; load the file
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    env = bundle["environment"]
    assert "device_identity" in env
    assert "driver" in env
    assert "rocm" in env
    assert "clang" in env
    assert "os" in env
    assert env["stack_pin"]["lock_file"] == "upstream.lock.json"
    assert env["stack_pin"]["lock_sha256"].startswith("sha256:")
    assert env["tool"]["name"] == "anychip"
    assert env["tool"]["version"]
    lock = json.loads((ROOT / "upstream.lock.json").read_text())
    assert env["stack_pin"]["rocm"] == lock["rocm"]["version"]


def test_private_mode_redacts_pii_and_makes_zero_network_calls(tmp_path):
    key_path = tmp_path / "key.json"
    bundle_path = tmp_path / "private-bundle.json"
    write_keypair(key_path, generate_keypair())
    activate_private()
    os.environ["ANYCHIP_PRIVATE"] = "1"
    with NetworkGuard() as guard:
        rc = trust_main([
            "--private", "export", "--sign", "--private",
            "--key", str(key_path),
            "--from-records", str(FIX / "records-with-pii.json"),
            "--bundle-id", "fixture-private",
            "--out", str(bundle_path),
        ])
        assert rc == 0
        rc_detect = anychip_cli.main([
            "--private", "detect", "--json",
            "--fixtures", str(FIXTURE_ADAPTERS),
        ])
        assert rc_detect == 0
    assert guard.attempts == []
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    blob = json.dumps(bundle)
    assert "FIXTURE-RAW-SERIAL-PRIVATE" not in blob
    assert "FIXTURE-HOST-UNRELEASED" not in blob
    assert "FIXTURE-USER-UNRELEASED" not in blob
    assert bundle["private"] is True
    expected = hash_serial("FIXTURE-RAW-SERIAL-PRIVATE")
    assert bundle["samples"][0]["serial_hash"] == expected
    assert "serial" not in bundle["samples"][0]
    verified = verify_bundle(bundle)
    assert verified["ok"] is True, verified


def test_redact_record_strips_hostname_username_serial():
    raw = {
        "hostname": "box.example",
        "username": "alice",
        "serial": "RAW123",
        "nested": {"unique_id": "RAW123"},
    }
    cleaned = redact_record(raw, force=True)
    blob = json.dumps(cleaned)
    assert "RAW123" not in blob
    assert cleaned["hostname"] == "[redacted]"
    assert cleaned["username"] == "[redacted]"
    assert cleaned["serial_hash"] == hash_serial("RAW123")
    assert "serial" not in cleaned


def test_cli_export_verify_import(tmp_path):
    key_path = tmp_path / "key.json"
    bundle_path = tmp_path / "bundle.json"
    imported = tmp_path / "imported"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "anychip_cli.py"),
         "keygen", "--out", str(key_path), "--json"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    proc = subprocess.run(
        [sys.executable, str(ROOT / "anychip_cli.py"),
         "export", "--sign", "--key", str(key_path),
         "--from-records", str(FIX / "records.json"),
         "--out", str(bundle_path)],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    proc = subprocess.run(
        [sys.executable, str(ROOT / "anychip_cli.py"),
         "verify", str(bundle_path)],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    proc = subprocess.run(
        [sys.executable, str(ROOT / "anychip_cli.py"),
         "import", str(bundle_path), "--out", str(imported)],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    files = list(imported.glob("*.json"))
    assert files


def test_report_card_trust_section_does_not_change_measured_numbers():
    report = report_card.build_report(
        "gfx1201", root=ROOT, fixtures=str(FIXTURE_ADAPTERS))
    assert report["trust"]["title"] == "Trust / signed results"
    md = report_card.render_markdown(report)
    html = report_card.render_html(report)
    assert "## Trust / signed results" in md
    assert "Trust / signed results" in html
    rows = {r["id"]: r for r in report["rows"]}
    assert rows["fp16_wmma_dense"]["measured"] == 49.9
    assert rows["int4_wmma_dense"]["measured"] == 370.4
    assert "BLOCKED" not in md


def test_community_signed_sample_fields_exist():
    readme = (ROOT / "samples" / "README.md").read_text(encoding="utf-8")
    assert "Phase 10" in readme
    schema = json.loads((ROOT / "samples" / "schema.json").read_text())
    assert "signed" in schema["properties"]["community"]["properties"]["signing_status"]["enum"]
