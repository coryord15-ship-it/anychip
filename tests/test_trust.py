"""Phase 10 trust, sharing, and private-mode tests. CPU-only.

Fixture files are labelled FIXTURE DATA. They are not measurements.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import report_card  # noqa: E402
from trust.bundle import export_bundle, import_bundle, verify_bundle  # noqa: E402
from trust.keys import generate_keypair, write_keypair  # noqa: E402
from trust.private import redact_obj  # noqa: E402

FIX = ROOT / "tests" / "fixtures" / "trust"
SAMPLES = ROOT / "tests" / "fixtures" / "unit_variation" / "samples-three.json"
TEMPLATE = ROOT / "matrix-repo-template"
FIXTURE_ADAPTERS = ROOT / "tests" / "fixtures" / "adapters" / "owner-roster.json"


class NetworkGuard:
    """Fail the test on any socket connect."""

    def __init__(self):
        self._orig_connect = socket.socket.connect
        self._orig_connect_ex = socket.socket.connect_ex
        self._orig_create = socket.create_connection

    def __enter__(self):
        guard = self

        def blocked_connect(sock, address):
            raise AssertionError(f"network connect forbidden: {address!r}")

        def blocked_connect_ex(sock, address):
            raise AssertionError(f"network connect_ex forbidden: {address!r}")

        def blocked_create(address, *args, **kwargs):
            raise AssertionError(
                f"network create_connection forbidden: {address!r}")

        socket.socket.connect = blocked_connect
        socket.socket.connect_ex = blocked_connect_ex
        socket.create_connection = blocked_create
        return guard

    def __exit__(self, exc_type, exc, tb):
        socket.socket.connect = self._orig_connect
        socket.socket.connect_ex = self._orig_connect_ex
        socket.create_connection = self._orig_create
        return False


def _key(tmp_path):
    path = tmp_path / "ed25519.json"
    write_keypair(path, generate_keypair())
    return path


def test_fixture_files_are_labelled():
    readme = (FIX / "README.md").read_text(encoding="utf-8")
    assert "FIXTURE DATA" in readme
    data = json.loads((FIX / "records-fixture.json").read_text(encoding="utf-8"))
    assert data["fixture"] is True
    assert "FIXTURE DATA" in data["label"]
    blob = json.dumps(data)
    assert "BLOCKED" not in blob


def test_signing_docs_explain_ed25519_choice():
    text = (ROOT / "trust" / "SIGNING.md").read_text(encoding="utf-8")
    assert "Ed25519" in text
    assert "cryptography" in text
    assert "Sigstore" in text
    assert "minisign" in text
    schema = json.loads((ROOT / "submissions" / "schema.json").read_text())
    assert schema["properties"]["schema"]["const"] == "anychip.submission.v1"


def test_signed_export_verify_import_round_trip(tmp_path):
    key = _key(tmp_path)
    bundle_path = tmp_path / "bundle.json"
    imported_path = tmp_path / "imported.json"
    bundle = export_bundle(
        records_path=FIX / "records-fixture.json",
        samples_path=SAMPLES,
        device="gfx1201",
        sku_id="rx-9070-xt",
        sclk_stamp=2516,
        sign=True,
        key_path=key,
        fixture=True,
        label="FIXTURE DATA - not a real measurement",
        root=ROOT,
    )
    bundle_path.write_text(json.dumps(bundle, indent=2, sort_keys=True) + "\n")
    verdict = verify_bundle(bundle, require_signature=True)
    assert verdict["ok"] is True
    assert verdict["environment_hash_ok"] is True
    assert verdict["result_hash_ok"] is True
    assert verdict["signature_ok"] is True
    assert bundle["boundary"]["sclk_stamp"] == 2516
    assert bundle["environment"]["sclk_stamp"] == 2516
    assert bundle["environment"]["stack_pin"]["lock_file"] == "upstream.lock.json"
    for sample in bundle["samples"]:
        assert "serial" not in sample
        assert str(sample["serial_hash"]).startswith("sha256:")
    stored = import_bundle(bundle_path, out_path=imported_path)
    assert stored["verified"] is True
    round_trip = json.loads(imported_path.read_text(encoding="utf-8"))
    assert round_trip["result_hash"] == bundle["result_hash"]
    os.environ["ANYCHIP_IMPORTED_BUNDLE"] = str(imported_path)
    try:
        report = report_card.build_report(
            "gfx1201", root=ROOT, fixtures=str(FIXTURE_ADAPTERS))
        assert report["imported"]["verified"] is True
        md = report_card.render_markdown(report)
        html = report_card.render_html(report)
        assert "## Imported submission" in md
        assert "Imported submission" in html
        assert bundle["result_hash"] in md
        # Existing measured numbers stay untouched.
        rows = {r["id"]: r for r in report["rows"]}
        profile = json.loads((ROOT / "chips" / "amd" / "gfx1201" / "profile.json").read_text(encoding="utf-8"))
        current = profile["substrate"]["iu4_wmma"]["settlement"]["feedback_matched_fb1"]["best_config_tops"]
        assert rows["int4_wmma_dense"]["measured"] == current
    finally:
        os.environ.pop("ANYCHIP_IMPORTED_BUNDLE", None)


def test_tamper_fails_verification(tmp_path):
    key = _key(tmp_path)
    bundle = export_bundle(
        records_path=FIX / "records-fixture.json",
        samples_path=SAMPLES,
        device="gfx1201",
        sku_id="rx-9070-xt",
        sclk_stamp=2516,
        sign=True,
        key_path=key,
        fixture=True,
        label="FIXTURE DATA - not a real measurement",
        root=ROOT,
    )
    tampered = json.loads(json.dumps(bundle))
    tampered["records"][0]["measured"] = 99.0
    verdict = verify_bundle(tampered, require_signature=True)
    assert verdict["ok"] is False
    assert verdict["result_hash_ok"] is False
    tampered_env = json.loads(json.dumps(bundle))
    tampered_env["environment"]["sclk_stamp"] = 1
    verdict_env = verify_bundle(tampered_env, require_signature=True)
    assert verdict_env["ok"] is False
    assert verdict_env["environment_hash_ok"] is False
    tampered_sig = json.loads(json.dumps(bundle))
    tampered_sig["signature"]["value"] = "A" * 88
    verdict_sig = verify_bundle(tampered_sig, require_signature=True)
    assert verdict_sig["ok"] is False
    assert verdict_sig["signature_ok"] is False


def test_cli_export_sign_verify(tmp_path):
    key = _key(tmp_path)
    out = tmp_path / "cli-bundle.json"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "anychip_cli.py"), "export",
         "--sign", "--key", str(key),
         "--records", str(FIX / "records-fixture.json"),
         "--samples", str(SAMPLES),
         "--device", "gfx1201", "--sku", "rx-9070-xt",
         "--sclk", "2516", "--fixture",
         "--label", "FIXTURE DATA - not a real measurement",
         "--out", str(out)],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    proc2 = subprocess.run(
        [sys.executable, str(ROOT / "anychip_cli.py"), "verify", str(out)],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc2.returncode == 0, proc2.stderr
    assert "ok" in proc2.stdout


def test_private_mode_redacts_and_makes_zero_network_calls(tmp_path):
    key = _key(tmp_path)
    hostname = socket.gethostname()
    dirty = {
        "hostname": hostname,
        "username": os.environ.get("USER") or "ubuntu",
        "serial": "RAW-SERIAL-DO-NOT-KEEP",
        "note": f"ran on {hostname}",
        "nested": {"unique_id": "RAW-UNIQUE"},
    }
    cleaned = redact_obj(dirty, private=True)
    blob = json.dumps(cleaned)
    assert "RAW-SERIAL-DO-NOT-KEEP" not in blob
    assert "RAW-UNIQUE" not in blob
    assert hostname not in blob
    assert cleaned["hostname"] == "redacted"

    out = tmp_path / "private-bundle.json"
    with NetworkGuard():
        bundle = export_bundle(
            records_path=FIX / "records-fixture.json",
            samples_path=SAMPLES,
            device="gfx1201",
            sku_id="rx-9070-xt",
            sclk_stamp=2516,
            sign=True,
            key_path=key,
            private=True,
            fixture=True,
            label="FIXTURE DATA - not a real measurement",
            root=ROOT,
        )
        out.write_text(json.dumps(bundle), encoding="utf-8")
        verdict = verify_bundle(bundle, require_signature=True)
        assert verdict["ok"] is True
        imported = import_bundle(bundle, out_path=tmp_path / "priv-import.json")
        assert imported["verified"] is True
    public_blob = json.dumps(bundle)
    assert hostname not in public_blob
    assert bundle["private"] is True
    assert "serial" not in public_blob or '"serial_hash"' in public_blob


def test_private_cli_zero_network(tmp_path):
    key = _key(tmp_path)
    out = tmp_path / "private-cli.json"
    env = os.environ.copy()
    env["ANYCHIP_PRIVATE"] = "1"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tests" / "run_with_socket_guard.py"),
         str(ROOT / "anychip_cli.py"), "--private",
         "export", "--sign", "--key", str(key),
         "--records", str(FIX / "records-fixture.json"),
         "--samples", str(SAMPLES),
         "--device", "gfx1201", "--sku", "rx-9070-xt",
         "--out", str(out)],
        capture_output=True, text=True, cwd=str(ROOT), env=env,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    bundle = json.loads(out.read_text(encoding="utf-8"))
    with NetworkGuard():
        verdict = verify_bundle(bundle, require_signature=True)
        assert verdict["ok"] is True
        report_card.build_report(
            "gfx1201", root=ROOT, fixtures=str(FIXTURE_ADAPTERS))


def test_matrix_template_builds_from_fixture_submissions(tmp_path):
    out = tmp_path / "site"
    proc = subprocess.run(
        [sys.executable, str(TEMPLATE / "build_matrix.py"),
         "--fixtures", "--out", str(out)],
        capture_output=True, text=True, cwd=str(TEMPLATE),
    )
    assert proc.returncode == 0, proc.stderr
    md = (out / "index.md").read_text(encoding="utf-8")
    html = (out / "index.html").read_text(encoding="utf-8")
    assert "FIXTURE DATA" in md
    assert "FIXTURE DATA" in html
    assert "rig-measured" in md
    assert "not a chip ceiling" in md
    assert "Apple Metal GPU (no baseline yet)" in md
    assert "NATIVE" in md
    assert "EMULATED" in md
    assert "WALL" in md
    # Kernel and workload columns stay separate.
    assert "FP16 WMMA kernel microbench" in md
    assert "FP16 real workload" in md
    matrix = json.loads((out / "matrix.json").read_text(encoding="utf-8"))
    kinds = {(c["column"], c.get("kind")) for c in matrix["cells"]}
    assert ("fp16_wmma_kernel", "kernel_microbench") in kinds
    assert ("fp16_workload", "workload") in kinds


def test_matrix_template_validate_pr_and_tamper():
    proc = subprocess.run(
        [sys.executable, str(TEMPLATE / "validate_pr.py"),
         "--incoming", str(TEMPLATE / "submissions" / "incoming"),
         "--accepted", str(TEMPLATE / "submissions" / "accepted"),
         "--fixtures", str(TEMPLATE / "submissions" / "fixtures")],
        capture_output=True, text=True, cwd=str(TEMPLATE),
    )
    assert proc.returncode == 0, proc.stderr
    fixture = json.loads(
        (TEMPLATE / "submissions" / "fixtures" / "fixture-9070-a.json")
        .read_text(encoding="utf-8"))
    fixture["records"][0]["measured"] = 42.0
    tamper_dir = TEMPLATE / "submissions" / "incoming"
    # Do not write into the template tree; verify via the helper instead.
    sys.path.insert(0, str(TEMPLATE))
    from verify_bundle import verify_bundle as template_verify  # noqa: E402
    verdict = template_verify(fixture, require_signature=True)
    assert verdict["ok"] is False


def test_matrix_template_security_docs_and_workflows():
    readme = (TEMPLATE / "README.md").read_text(encoding="utf-8")
    setup = (TEMPLATE / "SETUP.md").read_text(encoding="utf-8")
    contributing = (TEMPLATE / "CONTRIBUTING.md").read_text(encoding="utf-8")
    for text in (readme, contributing):
        assert "7 days" in text or "7-day" in text
        assert "owner approval" in text
        assert "Search existing" in text or "search existing" in text.lower()
    assert "probe, test, build, emulate" in readme
    assert "pull_request_target" in readme
    assert "self-hosted" in readme.lower() or "self-hosted" in setup.lower()
    assert "coryord15-ship-it" in (TEMPLATE / "CODEOWNERS").read_text()
    assert "branch ruleset" in setup.lower() or "Branch ruleset" in setup
    assert "secret scanning" in setup.lower()
    assert "push protection" in setup.lower()
    assert "Private vulnerability reporting" in setup
    assert "GitHub Actions" in setup
    workflows = list((TEMPLATE / ".github" / "workflows").glob("*.yml"))
    assert workflows
    for path in workflows:
        text = path.read_text(encoding="utf-8")
        assert "pull_request_target" not in text
        assert "self-hosted" not in text
        assert "ubuntu-latest" in text
        # Third-party actions pinned to 40-char SHAs.
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("- uses:") or stripped.startswith("uses:"):
                ref = stripped.split("uses:", 1)[1].strip().split()[0]
                if "@" in ref:
                    sha = ref.split("@", 1)[1]
                    assert len(sha) == 40, (path.name, ref)
                    assert all(c in "0123456789abcdef" for c in sha)
    validate = (TEMPLATE / ".github" / "workflows" / "validate-pr.yml").read_text()
    assert "pull_request:" in validate
    assert "contents: read" in validate
    dependabot = (TEMPLATE / ".github" / "dependabot.yml").read_text()
    assert "pip" in dependabot
    assert "github-actions" in dependabot
    assert (TEMPLATE / "SECURITY.md").is_file()
    assert (TEMPLATE / ".github" / "PULL_REQUEST_TEMPLATE.md").is_file()
    assert (TEMPLATE / ".github" / "CODEOWNERS").is_file()


def test_setup_requires_fresh_battery_before_public_repo():
    setup = (TEMPLATE / "SETUP.md").read_text(encoding="utf-8")
    collapsed = " ".join(setup.split())
    assert "fresh full battery" in collapsed
    assert "rerun fresh" in collapsed
    assert "all reports at once" in collapsed
    assert "rebuild in one move" in collapsed


def test_counting_basis_required_on_throughput_records(tmp_path):
    key = _key(tmp_path)
    bundle = export_bundle(
        records_path=FIX / "records-fixture.json",
        samples_path=SAMPLES,
        device="gfx1201",
        sku_id="rx-9070-xt",
        sclk_stamp=2516,
        sign=True,
        key_path=key,
        fixture=True,
        label="FIXTURE DATA - not a real measurement",
        root=ROOT,
    )
    rec = bundle["records"][0]
    assert rec["counting_basis"] == (
        "tops_v1: instr/s x dense-equivalent MACs x 2")
    assert rec["mac_table"]["iu4_wmma"] == 8192
    assert rec["mac_table"]["iu8_wmma"] == 4096
    assert rec["mac_table"]["f16_wmma"] == 4096
    assert rec["mac_table"]["swmmac_16x16x32"] == 8192
    assert rec["mac_table"]["swmmac_iu4_16x16x64"] == 16384
    assert rec["sclk_stamp"] == 2516
    assert rec["boundary"]["sclk_stamp"] == 2516
    stripped = json.loads(json.dumps(bundle))
    stripped["records"][0].pop("counting_basis")
    verdict = verify_bundle(stripped, require_signature=True)
    assert verdict["ok"] is False
    sys.path.insert(0, str(TEMPLATE))
    from verify_bundle import verify_bundle as template_verify
    fixture = json.loads(
        (TEMPLATE / "submissions" / "fixtures" / "fixture-9070-a.json")
        .read_text(encoding="utf-8"))
    assert template_verify(fixture, require_signature=True)["ok"] is True
    fixture["records"][0].pop("counting_basis", None)
    assert template_verify(fixture, require_signature=True)["ok"] is False


def test_actionlint_template_workflows():
    actionlint = None
    for cand in ("actionlint", "/usr/local/bin/actionlint"):
        proc = subprocess.run(["which", cand], capture_output=True, text=True)
        if proc.returncode == 0:
            actionlint = proc.stdout.strip()
            break
    if not actionlint:
        pytest.skip("actionlint is not installed")
    proc = subprocess.run(
        [actionlint, *[str(p) for p in
                       (TEMPLATE / ".github" / "workflows").glob("*.yml")]],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_no_blocked_in_phase10_sources():
    for path in list((ROOT / "trust").glob("*.py")) + [
            TEMPLATE / "build_matrix.py",
            TEMPLATE / "validate_pr.py",
            TEMPLATE / "verify_bundle.py"]:
        text = path.read_text(encoding="utf-8")
        assert "BLOCKED is not" in text or "BLOCKED" not in text or (
            "BLOCKED is not a" in text)
