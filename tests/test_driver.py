"""Phase 14 MCP handlers, JSON CLI, safety gates. CPU-only.

FIXTURE DATA only. Tests run without the optional mcp package.
MCP transport tests that need the official SDK are skipped when it
is not installed. Handler tests always run.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import anychip_cli  # noqa: E402
from driver.confirm import consume_token, issue_human_token  # noqa: E402
from driver.handlers import TOOL_NAMES, call_tool, list_tools  # noqa: E402
from driver.redact import contains_secret  # noqa: E402
from driver.resources import list_resources, read_resource  # noqa: E402
from driver.server import dispatch, mcp_available  # noqa: E402
from trust.keys import generate_keypair, write_keypair  # noqa: E402

INV = ROOT / "tests" / "fixtures" / "inventory" / "owner-rig.json"
IDS = ROOT / "tests" / "fixtures" / "ids"
RECORDS = ROOT / "tests" / "fixtures" / "trust" / "records-fixture.json"
ATTR = ROOT / "tests" / "fixtures" / "attribution"


def _agent():
    return {"agent_name": "fixture-agent", "agent_version": "0.0-fixture"}


def test_fixture_readme_labelled():
    text = (ROOT / "tests" / "fixtures" / "driver" / "README.md").read_text(
        encoding="utf-8")
    assert "FIXTURE DATA" in text


def test_tool_list_typed_and_no_confirm_issuer():
    tools = list_tools()
    names = [t["name"] for t in tools]
    assert names == list(TOOL_NAMES)
    assert "confirm" not in names
    assert "issue_token" not in names
    for tool in tools:
        schema = tool["inputSchema"]
        assert schema["type"] == "object"
        assert "agent_name" in schema["properties"]
        assert tool["description"]


def test_inventory_handler_fixture(tmp_path):
    payload = call_tool("inventory", {
        **_agent(),
        "fixtures": str(INV),
        "system": True,
        "dry_run": True,
    })
    assert payload["ok"] is True
    assert payload["driver"]["agent_name"] == "fixture-agent"
    assert payload["driver"]["anychip_version"]
    assert payload["driver"]["timestamp"]
    result = payload["result"]
    assert result["n_devices"] == 4
    assert result.get("fixture") is True
    blob = json.dumps(payload)
    assert "BLOCKED" not in blob
    assert "FIXTURE DATA" in blob or result.get("label")


def test_plan_handler_catalogs(tmp_path):
    for catalog in ("planned", "questions", "dtype-matrix", "ai-boxes"):
        payload = call_tool("plan", {
            **_agent(),
            "catalog": catalog,
            "out": str(tmp_path / catalog),
            "include_axes": True,
        })
        assert payload["ok"] is True, payload
        result = payload["result"]
        assert result["dry_run"] is True
        assert result["questions"]["n_cells"] > 0
        assert result["dtype_matrix"]["n_cells"] > 0
        assert result["ai_boxes"]["n_cells"] > 0
        assert "tok/s" in result["ai_boxes"]["kernel_vs_workload"]
        blob = json.dumps(payload)
        assert '"status": "BLOCKED"' not in blob


def test_run_defaults_to_dry_run(tmp_path):
    payload = call_tool("run", {
        **_agent(),
        "catalog": "fake",
        "out": str(tmp_path / "run"),
        "stop_after": 6,
    })
    assert payload["ok"] is True, payload
    assert payload["dry_run"] is True
    assert payload["result"]["dry_run"] is True
    assert payload["result"]["live"] is False


def test_run_live_requires_explicit_flag(tmp_path):
    payload = call_tool("run", {
        **_agent(),
        "catalog": "fake",
        "out": str(tmp_path / "live-denied"),
        "dry_run": False,
        "live": False,
    })
    # dry_run false without live still stays dry-run (default).
    assert payload["ok"] is True
    assert payload["dry_run"] is True


def test_destructive_gate_without_token(tmp_path):
    payload = call_tool("run", {
        **_agent(),
        "allow_destructive": True,
        "out": str(tmp_path / "dest"),
    })
    assert payload["ok"] is False
    assert payload["code"] == "safety"
    assert "confirm" in payload["error"].lower() or "token" in payload["error"].lower()


def test_mcp_cannot_self_issue_token():
    payload = call_tool("confirm", {"action": "destructive"})
    assert payload["ok"] is False
    payload = call_tool("issue_token", {})
    assert payload["ok"] is False
    names = [t["name"] for t in list_tools()]
    assert "confirm" not in names


def test_destructive_gate_with_human_token(tmp_path, monkeypatch):
    monkeypatch.setenv("ANYCHIP_CONFIRM_DIR", str(tmp_path / "confirm"))
    monkeypatch.setenv("ANYCHIP_CONFIRM_ALLOW_NON_TTY", "1")
    token = issue_human_token("destructive", stream=sys.stderr, require_tty=False)
    payload = call_tool("run", {
        **_agent(),
        "allow_destructive": True,
        "confirmation_token": token,
        "family": "error_recovery",
        "device": "gfx1201",
        "out": str(tmp_path / "dest-ok"),
    })
    assert payload["ok"] is True, payload
    assert payload["result"].get("human_confirmed") is True
    reused = call_tool("run", {
        **_agent(),
        "allow_destructive": True,
        "confirmation_token": token,
        "out": str(tmp_path / "dest-reuse"),
    })
    assert reused["ok"] is False


def test_report_and_system(tmp_path):
    chip = call_tool("report", {**_agent(), "device": "gfx1201"})
    assert chip["ok"] is True, chip
    assert chip["result"]["sku_id"]
    system = call_tool("report", {
        **_agent(),
        "system": True,
        "inventory_fixtures": str(INV),
        "out": str(tmp_path / "cards"),
    })
    assert system["ok"] is True, system
    assert system["result"]["system"]["n_devices"] == 4


def test_verify_counting_and_attribution():
    records = json.loads(RECORDS.read_text(encoding="utf-8"))
    payload = call_tool("verify", {
        **_agent(),
        "records": str(RECORDS),
        "allow_unsigned": True,
    })
    assert payload["ok"] is True
    # Fixture throughput rows lack tops_v1 fields until stamped; verify
    # reports counting problems rather than inventing a pass.
    result = payload["result"]
    assert result["counting_basis_id"] == "tops_v1"
    assert "tok/s" in result["kernel_vs_workload"]
    if records["records"][0].get("measured") is not None:
        assert result["counting_problems"]


def test_submit_never_returns_private_key(tmp_path):
    key = tmp_path / "ed25519.json"
    write_keypair(key, generate_keypair())
    out = tmp_path / "bundle.json"
    payload = call_tool("submit", {
        **_agent(),
        "records": str(RECORDS),
        "device": "gfx1201",
        "sku": "rx-9070-xt",
        "sclk": 2516,
        "key": str(key),
        "sign": True,
        "fixture": True,
        "label": "FIXTURE DATA - not a real measurement",
        "out": str(out),
    })
    assert payload["ok"] is True, payload
    blob = json.dumps(payload)
    assert "private_key" not in blob
    assert contains_secret(payload) is False
    bundle = json.loads(out.read_text(encoding="utf-8"))
    assert "private_key" not in json.dumps(bundle)
    assert bundle.get("signature")
    assert bundle.get("driver", {}).get("agent_name") == "fixture-agent"
    verified = call_tool("verify", {
        **_agent(),
        "bundle": str(out),
    })
    assert verified["ok"] is True, verified
    assert verified["result"]["ok"] is True


def test_ids_resolve_offline():
    payload = call_tool("ids_resolve", {
        **_agent(),
        "query": "pci_id=1002:13ff",
        "offline": True,
        "fixtures": str(IDS),
    })
    assert payload["ok"] is True, payload
    assert payload["result"]["allowlisted"] is True
    assert payload["result"]["never_auto_push"] is True


def test_fixpack_is_draft_only(tmp_path):
    payload = call_tool("fixpack", {
        **_agent(),
        "finding_id": "v_wmma_iu4",
        "out": str(tmp_path / "pack"),
    })
    assert payload["ok"] is True, payload
    assert payload["result"]["status"] == "DRAFT - NOT POSTED"
    assert payload["result"]["posted"] is False
    status = (tmp_path / "pack" / "STATUS.txt").read_text(encoding="utf-8")
    assert "DRAFT" in status


def test_resources_roadmap_and_runbook():
    uris = {row["uri"] for row in list_resources()}
    assert "anychip://LEARNING.md" in uris
    assert "anychip://LAYOUT.json" in uris
    assert "anychip://RUNBOOK.md" in uris
    assert "anychip://ROADMAP.md" in uris
    learning = read_resource("anychip://LEARNING.md")
    assert learning["exists"] is True
    layout = read_resource("anychip://LAYOUT.json")
    assert layout["exists"] is True
    runbook = read_resource("anychip://RUNBOOK.md")
    assert runbook["exists"] is True
    assert "detect" in runbook["text"]
    assert "Claude Desktop" in runbook["text"]
    roadmap = read_resource("anychip://ROADMAP.md")
    assert roadmap["exists"] is True
    agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert "RUNBOOK.md" in agents


def test_json_cli_plan_run_inventory(tmp_path, capsys):
    rc = anychip_cli.main([
        "inventory", "--json", "--fixtures", str(INV), "--system", "--dry-run",
    ])
    assert rc == 0
    inv = json.loads(capsys.readouterr().out)
    assert inv["n_devices"] == 4

    rc = anychip_cli.main([
        "plan", "--catalog", "ai-boxes", "--json",
        "--out", str(tmp_path / "plan"),
        "--agent-name", "cli-fixture", "--agent-version", "1",
    ])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["ok"] is True
    assert plan["driver"]["agent_name"] == "cli-fixture"
    assert plan["result"]["ai_boxes"]["n_cells"] > 0

    rc = anychip_cli.main([
        "run", "--catalog", "fake", "--json",
        "--out", str(tmp_path / "run"), "--stop-after", "4",
    ])
    assert rc == 0
    run = json.loads(capsys.readouterr().out)
    assert run["ok"] is True
    assert run["dry_run"] is True


def test_json_on_probe_and_scheduler_clis(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(ROOT / "battery_scheduler.py"),
         "--dry-run", "--catalog", "fake", "--plan-only", "--json",
         "--out", str(tmp_path / "sched")],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["schema"] == "anychip.battery.plan.v1"
    proc = subprocess.run(
        [sys.executable, "-m", "gpu_probes", "list", "--json"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    json.loads(proc.stdout)
    proc = subprocess.run(
        [sys.executable, "-m", "platform_probes", "list", "--json"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    json.loads(proc.stdout)
    proc = subprocess.run(
        [sys.executable, str(ROOT / "anychip_cli.py"),
         "ai-boxes", "list", "--json"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    json.loads(proc.stdout)
    proc = subprocess.run(
        [sys.executable, str(ROOT / "anychip_cli.py"),
         "dtype-matrix", "list", "--json"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    json.loads(proc.stdout)


def _mcp_roundtrip(messages):
    """Drive the stdlib MCP dispatcher (no mcp package required)."""
    client = {}
    replies = []
    for message in messages:
        reply = dispatch(message, client_info=client)
        if reply is not None:
            replies.append(reply)
    return replies


def test_mcp_dispatch_end_to_end_dry_run(tmp_path):
    replies = _mcp_roundtrip([
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2024-11-05",
                    "clientInfo": {"name": "e2e-fixture", "version": "1"},
                    "capabilities": {}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "resources/read",
         "params": {"uri": "anychip://RUNBOOK.md"}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
         "params": {"name": "inventory",
                    "arguments": {"fixtures": str(INV), "system": True}}},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call",
         "params": {"name": "plan",
                    "arguments": {"catalog": "fake",
                                  "out": str(tmp_path / "plan")}}},
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call",
         "params": {"name": "run",
                    "arguments": {"catalog": "fake",
                                  "out": str(tmp_path / "run"),
                                  "stop_after": 4}}},
        {"jsonrpc": "2.0", "id": 7, "method": "tools/call",
         "params": {"name": "report",
                    "arguments": {"device": "gfx1201"}}},
    ])
    by_id = {r["id"]: r for r in replies}
    assert by_id[1]["result"]["serverInfo"]["name"] == "anychip"
    names = [t["name"] for t in by_id[2]["result"]["tools"]]
    assert "inventory" in names and "confirm" not in names
    assert "RUNBOOK" in by_id[3]["result"]["contents"][0]["text"]
    inv = by_id[4]["result"]["structuredContent"]
    assert inv["ok"] is True
    assert inv["driver"]["agent_name"] == "e2e-fixture"
    plan = by_id[5]["result"]["structuredContent"]
    assert plan["ok"] is True
    run = by_id[6]["result"]["structuredContent"]
    assert run["ok"] is True
    assert run["dry_run"] is True
    report = by_id[7]["result"]["structuredContent"]
    assert report["ok"] is True


def test_mcp_stdio_subprocess_session(tmp_path):
    """Scripted stdio session against python -m driver."""
    env = os.environ.copy()
    env["ANYCHIP_MCP_STDLIB"] = "1"
    proc = subprocess.Popen(
        [sys.executable, "-m", "driver"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(ROOT),
        env=env,
    )

    def send(obj):
        body = json.dumps(obj).encode("utf-8")
        proc.stdin.write(f"Content-Length: {len(body)}\r\n\r\n".encode("ascii"))
        proc.stdin.write(body)
        proc.stdin.flush()

    def recv():
        header = b""
        while b"\r\n\r\n" not in header:
            chunk = proc.stdout.read(1)
            if not chunk:
                err = proc.stderr.read().decode("utf-8", "replace")
                raise AssertionError(f"MCP server closed stdout: {err}")
            header += chunk
        length = int(header.decode("ascii").split(":")[1].strip().split()[0])
        body = proc.stdout.read(length)
        return json.loads(body.decode("utf-8"))

    try:
        send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
              "params": {"protocolVersion": "2024-11-05",
                         "capabilities": {},
                         "clientInfo": {"name": "stdio-e2e", "version": "1"}}})
        init = recv()
        assert init["result"]["serverInfo"]["name"] == "anychip"
        send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        send({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
              "params": {"name": "inventory",
                         "arguments": {"fixtures": str(INV)}}})
        inv = recv()
        content = inv["result"]["structuredContent"]
        assert content["ok"] is True
        send({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
              "params": {"name": "run",
                         "arguments": {"catalog": "fake",
                                       "out": str(tmp_path / "stdio-run"),
                                       "stop_after": 3}}})
        run = recv()
        assert run["result"]["structuredContent"]["dry_run"] is True
    finally:
        proc.kill()
        proc.wait(timeout=5)


@pytest.mark.skipif(not mcp_available(), reason="optional mcp package not installed")
def test_official_mcp_sdk_importable():
    import mcp  # noqa: F401
    try:
        from mcp.server.fastmcp import FastMCP
        assert FastMCP is not None
    except Exception:
        from mcp.server.mcpserver import MCPServer
        assert MCPServer is not None


def test_platform_cli_destructive_requires_token(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-m", "platform_probes", "smoke",
         "--family", "error_recovery", "--allow-destructive",
         "--out", str(tmp_path / "smoke")],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc.returncode == 2
    assert "confirm" in (proc.stderr + proc.stdout).lower() or \
        "token" in (proc.stderr + proc.stdout).lower()
