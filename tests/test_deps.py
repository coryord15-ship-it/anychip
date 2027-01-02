"""C6 dependency manifest, check, and gap-only install. CPU-only.

Fixture files under tests/fixtures/deps/ are labelled FIXTURE DATA.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dependencies.check import check_deps  # noqa: E402
from dependencies.docs import render_dependencies_md  # noqa: E402
from dependencies.install import plan_install  # noqa: E402
from dependencies.load import load_manifest, validate_manifest  # noqa: E402
from driver.handlers import call_tool  # noqa: E402

FIX = ROOT / "tests" / "fixtures" / "deps" / "mixed-env.json"


def test_manifest_schema_and_pins_cite_records():
    manifest = load_manifest(ROOT)
    assert validate_manifest(manifest) == []
    assert manifest["measured_stack"] == "ROCm 7.2.4"
    by_id = {e["id"]: e for e in manifest["entries"]}
    assert by_id["rocm"]["version"] == "7.2.4"
    assert by_id["rocm"]["pin_status"] == "pinned"
    assert any("upstream.lock.json" in (ev.get("path") or "")
               for ev in by_id["rocm"]["evidence"])
    assert by_id["aiter"]["pin_status"] == "unpinned"
    assert by_id["aiter"]["version"] is None
    assert by_id["asan-diagnostic"]["pin_status"] == "unpinned"
    assert by_id["spirv-tools"]["pin_status"] == "unpinned"
    assert by_id["glslang"]["version"] == "15.1.0"
    assert by_id["pytorch-rocm"]["version"] == "2.11.0+rocm7.2"
    assert by_id["miopen"]["ships_with"] == "rocm"
    assert "pinned" in manifest["lanes"] and "latest" in manifest["lanes"]
    assert by_id["rocm"]["latest_version"]
    assert by_id["aiter"]["version"] is None
    assert by_id["vulkan-radv"]["latest_status"] == "needs-watch"
    orders = [e["run_order"] for e in manifest["entries"]]
    assert orders == sorted(orders)
    blob = json.dumps(manifest)
    assert "BLOCKED" not in blob


def test_unpinned_entries_do_not_invent_versions():
    manifest = load_manifest(ROOT)
    for entry in manifest["entries"]:
        if entry["pin_status"] == "unpinned":
            assert entry.get("version") in (None, "")
            assert "needs-evidence" in (entry.get("version_note") or "")


def test_fixture_detects_present_missing_wrong_version():
    report = check_deps(root=ROOT, fixture=str(FIX))
    assert report["fixture"] is True
    assert "FIXTURE DATA" in report["label"]
    by_id = {row["id"]: row for row in report["entries"]}
    assert by_id["rocm"]["status"] == "present"
    assert by_id["miopen"]["status"] == "present"
    assert by_id["glslang"]["status"] == "present"
    assert by_id["pytorch-rocm"]["status"] == "wrong-version"
    assert by_id["vulkan-radv"]["status"] == "missing"
    assert by_id["aiter"]["status"] == "missing"
    assert by_id["hipblaslt-rocblas-source-pair"]["status"] == "needs-evidence"
    assert by_id["spirv-tools"]["status"] == "needs-evidence"
    assert "pytorch-rocm" in report["gaps"]
    assert "vulkan-radv" in report["gaps"]
    assert "rocm" not in report["gaps"]
    assert "miopen" not in report["gaps"]


def test_install_is_dry_run_and_covers_gaps_only():
    plan = plan_install(root=ROOT, fixture=str(FIX), live=False)
    assert plan["dry_run"] is True
    assert plan["network_used"] is False
    assert plan["sudo_used"] is False
    skipped = {row["id"] for row in plan["skipped"]}
    actions = {row["id"] for row in plan["actions"]}
    assert "miopen" in skipped
    assert "rocm" in skipped
    assert "pytorch-rocm" in actions
    assert "vulkan-radv" in actions
    assert "miopen" not in actions
    assert all(row.get("execute") is False for row in plan["actions"])


def test_install_live_still_does_not_use_network():
    plan = plan_install(root=ROOT, fixture=str(FIX), live=True, dry_run=False)
    assert plan["dry_run"] is False
    assert plan["network_used"] is False
    assert plan["sudo_used"] is False


def test_dependencies_md_matches_manifest():
    rendered = render_dependencies_md(root=ROOT)
    committed = (ROOT / "DEPENDENCIES.md").read_text(encoding="utf-8")
    assert committed == rendered
    assert "Joe runs the PC-side C6 pass" in committed
    assert "UNPINNED" in committed
    assert "7.2.4" in committed


def test_python_check_uses_chosen_interpreter(tmp_path):
    from dependencies.check import check_deps, format_check, resolve_python

    fake = tmp_path / "python"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "print('2.11.0+rocm7.2')\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    report = check_deps(root=ROOT, python=str(fake))
    assert report["python"] == str(fake)
    torch = next(row for row in report["entries"] if row["id"] == "pytorch-rocm")
    assert torch["found_version"] == "2.11.0+rocm7.2"
    assert torch["status"] == "present"
    text = format_check(report)
    assert f"python interpreter checked: {fake}" in text
    assert "pin=" in text and "found=" in text
    assert resolve_python(str(fake)) == str(fake)


def test_cli_check_and_validate():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "anychip_cli.py"), "deps", "validate"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    proc2 = subprocess.run(
        [sys.executable, str(ROOT / "anychip_cli.py"), "deps", "check",
         "--fixture", str(FIX), "--json"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc2.returncode == 0, proc2.stderr
    payload = json.loads(proc2.stdout)
    assert payload["counts"]["wrong-version"] >= 1
    assert payload["counts"]["missing"] >= 1
    proc3 = subprocess.run(
        [sys.executable, str(ROOT / "anychip_cli.py"), "deps", "install",
         "--fixture", str(FIX), "--dry-run", "--json"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc3.returncode == 0, proc3.stderr
    plan = json.loads(proc3.stdout)
    assert plan["dry_run"] is True


def test_mcp_deps_tools():
    check = call_tool("deps_check", {
        "agent_name": "fixture-agent",
        "fixture": str(FIX),
    })
    assert check["ok"] is True, check
    assert check["result"]["fixture"] is True
    inst = call_tool("deps_install", {
        "agent_name": "fixture-agent",
        "fixture": str(FIX),
    })
    assert inst["ok"] is True, inst
    assert inst["result"]["dry_run"] is True
    live = call_tool("deps_install", {
        "fixture": str(FIX),
        "live": True,
        "dry_run": False,
    })
    assert live["ok"] is True, live
    assert live["result"]["network_used"] is False


def test_latest_lane_and_container_host_provided():
    latest = check_deps(root=ROOT, fixture=str(FIX), lane="latest")
    assert latest["lane"] == "latest"
    container = check_deps(
        root=ROOT, fixture=str(FIX), lane="pinned", container=True)
    by_id = {row["id"]: row for row in container["entries"]}
    assert by_id["amdgpu-driver"]["status"] == "host-provided"
    assert by_id["vulkan-radv"]["status"] == "host-provided"
    assert "vulkan-radv" not in container["pinned_failures"]


def test_watcher_bumps_latest_only_and_skips_duplicates():
    from dependencies.watch import watch_latest
    report = watch_latest(
        root=ROOT,
        fixture=json.loads(
            (ROOT / "tests/fixtures/deps/watch-upstream.json").read_text()),
        checked="2027-01-01",
    )
    assert report["pinned_lane_touched"] is False
    assert report["action"] == "would-open-pr"
    ids = {b["id"] for b in report["bumps"]}
    assert "aiter" in ids
    assert "vulkan-radv" in ids
    proposed = {e["id"]: e for e in report["proposed_manifest"]["entries"]}
    original = {e["id"]: e for e in load_manifest(ROOT)["entries"]}
    assert proposed["rocm"]["version"] == original["rocm"]["version"]
    assert proposed["aiter"]["version"] is None
    assert proposed["aiter"]["latest_version"] == "v0.1.99"
    dup = watch_latest(
        root=ROOT,
        fixture=json.loads(
            (ROOT / "tests/fixtures/deps/watch-open.json").read_text()),
    )
    assert dup["action"] == "skip-duplicate"


def test_dockerfiles_generated_from_manifest():
    from dependencies.docker_gen import render_dockerfile
    pinned = render_dockerfile("pinned", root=ROOT)
    latest = render_dockerfile("latest", root=ROOT)
    assert "7.2.4-complete" in pinned
    assert "ANYCHIP_LANE=pinned" in pinned
    assert "update_glslang_sources.py" in pinned
    assert "cd /tmp/glslang" in pinned
    assert "download.pytorch.org/whl/rocm7.2" in pinned
    assert "torch==2.11.0" in pinned
    assert "RUN anychip deps check --lane pinned --container --strict" in pinned
    assert "unknown instruction" not in pinned
    assert "\nif [" not in pinned
    assert "7.14.0-full" in latest
    committed = (ROOT / "containers" / "Dockerfile.pinned").read_text()
    assert committed == pinned
