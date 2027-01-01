"""AnyChip MCP server (stdio).

Uses the official Python ``mcp`` SDK when it is installed. Otherwise a
stdlib JSON-RPC stdio loop speaks the same methods so CI can run
without the optional dependency. Tool handlers live in
``driver.handlers`` and do not import mcp.
"""
from __future__ import annotations

import json
import os
import sys

from driver.handlers import call_tool, list_tools
from driver.metadata import anychip_version
from driver.resources import list_resources, read_resource

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "anychip"


def mcp_available():
    try:
        import mcp  # noqa: F401
        return True
    except ImportError:
        return False


def _read_message(stdin):
    """Read one MCP stdio message (Content-Length framing or a JSON line).

    Returns ``(message, framed)``.
    """
    header = stdin.readline()
    if header == "":
        return None, True
    if header.lower().startswith("content-length:"):
        length = int(header.split(":", 1)[1].strip())
        while True:
            line = stdin.readline()
            if line in ("", "\n", "\r\n"):
                break
        body = stdin.read(length)
        return json.loads(body), True
    text = header.strip()
    if not text:
        return _read_message(stdin)
    return json.loads(text), False


def _write_message(stdout, payload, *, framed=True):
    body = json.dumps(payload, default=str)
    if framed:
        data = body.encode("utf-8")
        stdout.write(f"Content-Length: {len(data)}\r\n\r\n")
        stdout.flush()
        stdout.buffer.write(data)
        stdout.buffer.flush()
    else:
        stdout.write(body + "\n")
        stdout.flush()


def _result(msg_id, result):
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def _error(msg_id, code, message):
    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": code, "message": message},
    }


def dispatch(message, *, client_info=None):
    method = message.get("method")
    msg_id = message.get("id")
    params = message.get("params") or {}
    if method == "initialize":
        info = params.get("clientInfo") or {}
        if client_info is not None:
            client_info.clear()
            client_info.update(info)
        return _result(msg_id, {
            "protocolVersion": params.get("protocolVersion") or PROTOCOL_VERSION,
            "capabilities": {
                "tools": {"listChanged": False},
                "resources": {"listChanged": False},
            },
            "serverInfo": {
                "name": SERVER_NAME,
                "version": anychip_version(),
            },
        })
    if method == "notifications/initialized":
        return None
    if method == "ping":
        return _result(msg_id, {})
    if method == "tools/list":
        return _result(msg_id, {"tools": list_tools()})
    if method == "tools/call":
        name = params.get("name")
        arguments = dict(params.get("arguments") or {})
        if client_info:
            arguments.setdefault("agent_name", client_info.get("name"))
            arguments.setdefault("agent_version", client_info.get("version"))
        payload = call_tool(name, arguments)
        text = json.dumps(payload, indent=2, sort_keys=True, default=str)
        return _result(msg_id, {
            "content": [{"type": "text", "text": text}],
            "structuredContent": payload,
            "isError": not payload.get("ok", False),
        })
    if method == "resources/list":
        resources = []
        for row in list_resources():
            resources.append({
                "uri": row["uri"],
                "name": row["name"],
                "description": row["description"],
                "mimeType": row["mimeType"],
            })
        return _result(msg_id, {"resources": resources})
    if method == "resources/read":
        uri = params.get("uri")
        try:
            resource = read_resource(uri)
        except KeyError as exc:
            return _error(msg_id, -32002, str(exc))
        return _result(msg_id, {
            "contents": [{
                "uri": resource["uri"],
                "mimeType": resource["mimeType"],
                "text": resource["text"],
            }],
        })
    if msg_id is None:
        return None
    return _error(msg_id, -32601, f"method not found: {method}")


def serve_stdlib(stdin=None, stdout=None):
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    client_info = {}
    framed = True
    while True:
        try:
            message, framed = _read_message(stdin)
        except json.JSONDecodeError as exc:
            _write_message(stdout, _error(None, -32700, str(exc)), framed=framed)
            continue
        if message is None:
            return 0
        reply = dispatch(message, client_info=client_info)
        if reply is not None:
            _write_message(stdout, reply, framed=framed)


def _sdk_app():
    """Return a FastMCP (v1) or MCPServer (v2) app, or None."""
    try:
        from mcp.server.fastmcp import FastMCP
        try:
            return FastMCP(SERVER_NAME, version=anychip_version())
        except TypeError:
            return FastMCP(SERVER_NAME)
    except Exception:
        pass
    try:
        from mcp.server.mcpserver import MCPServer
        return MCPServer(SERVER_NAME, version=anychip_version())
    except Exception:
        return None


def serve_sdk():
    """Run the official mcp SDK server over stdio."""
    app = _sdk_app()
    if app is None:
        return serve_stdlib()

    def _bind(tool_name):
        def _tool(**kwargs):
            return call_tool(tool_name, kwargs)
        _tool.__name__ = tool_name
        _tool.__doc__ = next(
            t["description"] for t in list_tools() if t["name"] == tool_name)
        return _tool

    for tool in list_tools():
        app.add_tool(
            _bind(tool["name"]),
            name=tool["name"],
            description=tool["description"],
        )

    def roadmap_resource() -> str:
        return read_resource("anychip://ROADMAP.md")["text"]

    def runbook_resource() -> str:
        return read_resource("anychip://RUNBOOK.md")["text"]

    if hasattr(app, "resource"):
        app.resource("anychip://ROADMAP.md")(roadmap_resource)
        app.resource("anychip://RUNBOOK.md")(runbook_resource)
    app.run(transport="stdio")
    return 0


def serve():
    # Keep handler prints off the MCP stdout channel.
    real_stdout = sys.stdout
    sys.stdout = sys.stderr
    try:
        force_stdlib = os.environ.get("ANYCHIP_MCP_STDLIB") == "1"
        if mcp_available() and not force_stdlib:
            try:
                sys.stdout = real_stdout
                return serve_sdk()
            except Exception:
                sys.stdout = sys.stderr
                return serve_stdlib(stdout=real_stdout)
        return serve_stdlib(stdout=real_stdout)
    finally:
        sys.stdout = real_stdout


def main(argv=None):
    return serve()


if __name__ == "__main__":
    sys.exit(main())
