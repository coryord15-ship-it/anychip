"""Phase 14 driver: MCP tools, JSON CLI, and safety gates.

Any AI with command access can drive AnyChip through the same
handlers. Dry-run is the default. Live execution needs an explicit
flag. Destructive tests need a human-confirmation token the MCP
server cannot issue. Signing keys never leave the PC and never
appear in tool output. Nothing posts to GitHub or upstream.
"""
from __future__ import annotations

from driver.handlers import TOOL_NAMES, call_tool, list_tools
from driver.metadata import ANYCHIP_VERSION, driver_stamp
from driver.safety import SafetyError

__all__ = [
    "ANYCHIP_VERSION",
    "TOOL_NAMES",
    "SafetyError",
    "call_tool",
    "driver_stamp",
    "list_tools",
]
