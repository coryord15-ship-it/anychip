"""Parse per-chip SETTINGS-AND-SUGGESTIONS.md recorded settings blocks."""
from __future__ import annotations

import re
from pathlib import Path

HEADING_RE = re.compile(r"^## (.+?)\s*$")
ENTRY_RE = re.compile(r"^### (.+?)\s*$")
FIELD_RE = re.compile(r"^- \*\*(.+?):\*\*\s*(.*)$")

SETTING_FIELD_MAP = {
    "Id": "id",
    "Date": "date",
    "BIOS/firmware": "bios_firmware",
    "Driver and stack": "driver_stack",
    "Power limit / undervolt / overclock": "power_limit",
    "Memory clocks": "memory_clocks",
    "OS and kernel": "os_kernel",
    "Cooling": "cooling",
    "Resizable BAR": "resizable_bar",
    "iGPU enabled": "igpu",
    "Environment variables": "env_overrides",
    "Recorded by": "recorded_by",
}

COMPARE_SETTING_KEYS = (
    "driver_stack",
    "power_limit",
    "memory_clocks",
    "cooling",
    "bios_firmware",
    "resizable_bar",
    "igpu",
    "env_overrides",
    "os_kernel",
)

UNKNOWN_PREFIXES = ("unknown", "n/a", "none recorded", "not recorded")


def _split_sections(text):
    sections = {}
    current = None
    for line in (text or "").splitlines():
        match = HEADING_RE.match(line)
        if match:
            current = match.group(1).strip()
            sections.setdefault(current, [])
            continue
        if current is not None:
            sections[current].append(line)
    return {name: "\n".join(lines).strip() for name, lines in sections.items()}


def parse_settings_text(text):
    sections = _split_sections(text)
    body = sections.get("Recorded settings") or ""
    blocks = []
    heading = None
    fields = {}
    for raw in body.splitlines():
        line = raw.rstrip()
        entry = ENTRY_RE.match(line)
        if entry:
            if heading is not None:
                blocks.append(_normalize_block(heading, fields))
            heading = entry.group(1).strip()
            fields = {}
            continue
        if heading is None:
            continue
        field = FIELD_RE.match(line.strip())
        if field:
            fields[field.group(1).strip()] = field.group(2).strip()
    if heading is not None:
        blocks.append(_normalize_block(heading, fields))
    by_id = {}
    for block in blocks:
        sid = block.get("id")
        if sid:
            by_id[sid] = block
    return {"blocks": blocks, "by_id": by_id}


def _normalize_block(heading, fields):
    block = {"heading": heading, "raw_fields": dict(fields)}
    for src, dest in SETTING_FIELD_MAP.items():
        block[dest] = fields.get(src)
    return block


def parse_settings_path(path):
    path = Path(path)
    if not path.is_file():
        return {"blocks": [], "by_id": {}}
    return parse_settings_text(path.read_text(encoding="utf-8"))


def setting_is_unknown(value):
    text = str(value or "").strip().lower()
    if not text:
        return True
    return any(text.startswith(prefix) for prefix in UNKNOWN_PREFIXES)


def settings_fingerprint(block):
    block = block or {}
    return tuple(
        (key, str(block.get(key) or "unknown"))
        for key in COMPARE_SETTING_KEYS
    )


def differing_setting_keys(a, b):
    a = a or {}
    b = b or {}
    changed = []
    for key in COMPARE_SETTING_KEYS:
        left = str(a.get(key) or "").strip()
        right = str(b.get(key) or "").strip()
        if left != right:
            changed.append(key)
    return changed
