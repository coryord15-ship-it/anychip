#!/usr/bin/env python3
"""Validate SUGGESTIONS.md entries against the living-roadmap template.

Stdlib only. Exit 0 when every entry under Open proposals, Accepted, and
Declined has the required fields. Empty sections (or a lone "_None yet._")
are valid.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REQUIRED_FIELDS = (
    "Title",
    "Proposer",
    "Date",
    "What to probe/build/emulate",
    "Matrix axes",
    "Why it's valuable",
    "Which phase it fits",
    "Evidence/links",
)
DECLINED_EXTRA = ("Reason",)
SECTIONS = ("Open proposals", "Accepted", "Declined")
SETTINGS_SECTIONS = (
    "Recorded settings",
    "Make suggestions",
    "Open proposals",
    "Accepted",
    "Declined",
)
SETTINGS_FIELDS = (
    "Id",
    "Date",
    "BIOS/firmware",
    "Driver and stack",
    "Power limit / undervolt / overclock",
    "Memory clocks",
    "OS and kernel",
    "Cooling",
    "Resizable BAR",
    "iGPU enabled",
    "Environment variables",
    "Recorded by",
)
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
HEADING_RE = re.compile(r"^## (.+?)\s*$")
ENTRY_RE = re.compile(r"^### (.+?)\s*$")
FIELD_RE = re.compile(r"^- \*\*(.+?):\*\*\s*(.*)$")
EMPTY_MARKERS = {"", "_none yet._", "none yet.", "none yet"}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _split_sections(text: str) -> dict[str, str]:
    sections: dict[str, list[str]] = {}
    current = None
    for line in text.splitlines():
        match = HEADING_RE.match(line)
        if match:
            current = match.group(1).strip()
            sections.setdefault(current, [])
            continue
        if current is not None:
            sections[current].append(line)
    return {name: "\n".join(lines).strip() for name, lines in sections.items()}


def _is_empty_section(body: str) -> bool:
    stripped = body.strip()
    if stripped.lower() in EMPTY_MARKERS:
        return True
    # Allow a short italic placeholder and nothing else.
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    return len(lines) == 1 and lines[0].lower() in EMPTY_MARKERS


def _parse_entries(body: str) -> list[tuple[str, dict[str, str], list[str]]]:
    entries: list[tuple[str, dict[str, str], list[str]]] = []
    heading = None
    fields: dict[str, str] = {}
    extras: list[str] = []
    for raw in body.splitlines():
        line = raw.rstrip()
        entry_match = ENTRY_RE.match(line)
        if entry_match:
            if heading is not None:
                entries.append((heading, fields, extras))
            heading = entry_match.group(1).strip()
            fields = {}
            extras = []
            continue
        if heading is None:
            continue
        field_match = FIELD_RE.match(line.strip())
        if field_match:
            name = field_match.group(1).strip()
            value = field_match.group(2).strip()
            if name in fields:
                extras.append(f"duplicate field {name!r}")
            fields[name] = value
        elif line.strip().startswith("- "):
            extras.append(f"unparsed list item: {line.strip()}")
    if heading is not None:
        entries.append((heading, fields, extras))
    return entries


def validate_text(text: str) -> list[str]:
    errors: list[str] = []
    sections = _split_sections(text)
    for name in SECTIONS:
        if name not in sections:
            errors.append(f"missing section: ## {name}")
            continue
        body = sections[name]
        if _is_empty_section(body):
            continue
        entries = _parse_entries(body)
        if not entries:
            errors.append(
                f"section {name!r} is not empty and has no ### entries"
            )
            continue
        required = REQUIRED_FIELDS + (DECLINED_EXTRA if name == "Declined" else ())
        for heading, fields, extras in entries:
            prefix = f"{name} / {heading}"
            for extra in extras:
                errors.append(f"{prefix}: {extra}")
            for field in required:
                if field not in fields:
                    errors.append(f"{prefix}: missing field {field!r}")
                elif not fields[field]:
                    errors.append(f"{prefix}: empty field {field!r}")
            date = fields.get("Date", "")
            if date and not DATE_RE.match(date):
                errors.append(f"{prefix}: Date must be YYYY-MM-DD, got {date!r}")
            title = fields.get("Title", "")
            if title and heading and title != heading:
                errors.append(
                    f"{prefix}: Title field {title!r} does not match heading"
                )
            if name != "Declined" and "Reason" in fields:
                errors.append(
                    f"{prefix}: Reason is only used on Declined entries"
                )
    return errors


def validate_path(path: Path) -> list[str]:
    if not path.is_file():
        return [f"file not found: {path}"]
    return validate_text(path.read_text(encoding="utf-8"))


def validate_settings_text(text: str, *, path: str = "SETTINGS-AND-SUGGESTIONS.md") -> list[str]:
    errors: list[str] = []
    sections = _split_sections(text)
    if "For AI agents" not in sections and "## For AI agents" not in text:
        errors.append(f"{path}: missing section: ## For AI agents")
    if "Make suggestions:" not in text and "make suggestions" not in text.lower():
        errors.append(f"{path}: missing 'make suggestions' line")
    for name in SETTINGS_SECTIONS:
        if name not in sections:
            errors.append(f"{path}: missing section: ## {name}")
            continue
        body = sections[name]
        if _is_empty_section(body):
            continue
        entries = _parse_entries(body)
        if not entries:
            errors.append(
                f"{path}: section {name!r} is not empty and has no ### entries"
            )
            continue
        if name == "Recorded settings":
            required = SETTINGS_FIELDS
        else:
            required = REQUIRED_FIELDS + (DECLINED_EXTRA if name == "Declined" else ())
        for heading, fields, extras in entries:
            prefix = f"{path}: {name} / {heading}"
            for extra in extras:
                errors.append(f"{prefix}: {extra}")
            for field in required:
                if field not in fields:
                    errors.append(f"{prefix}: missing field {field!r}")
                elif not fields[field]:
                    errors.append(f"{prefix}: empty field {field!r}")
            date = fields.get("Date", "")
            if date and not DATE_RE.match(date):
                errors.append(f"{prefix}: Date must be YYYY-MM-DD, got {date!r}")
            if name != "Recorded settings":
                title = fields.get("Title", "")
                if title and heading and title != heading:
                    errors.append(
                        f"{prefix}: Title field {title!r} does not match heading"
                    )
    lowered = " ".join(text.lower().split())
    if "never change measured" not in lowered and "never changes measured" not in lowered:
        errors.append(f"{path}: must state that settings never change measured values")
    return errors


def validate_settings_path(path: Path) -> list[str]:
    path = Path(path)
    if not path.is_file():
        return [f"file not found: {path}"]
    return validate_settings_text(path.read_text(encoding="utf-8"), path=str(path))


def validate_all_settings(root: Path | None = None) -> list[str]:
    root = Path(root) if root else _repo_root()
    errors: list[str] = []
    chips = root / "chips"
    if not chips.is_dir():
        return errors
    for path in sorted(chips.glob("*/*/SETTINGS-AND-SUGGESTIONS.md")):
        errors.extend(validate_settings_path(path))
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path",
        nargs="?",
        default=str(_repo_root() / "SUGGESTIONS.md"),
        help="path to SUGGESTIONS.md",
    )
    parser.add_argument(
        "--settings",
        action="store_true",
        help="also validate chips/*/*/SETTINGS-AND-SUGGESTIONS.md",
    )
    args = parser.parse_args(argv)
    errors = validate_path(Path(args.path))
    if args.settings:
        errors.extend(validate_all_settings())
    if errors:
        print("SUGGESTIONS.md template check failed:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(f"SUGGESTIONS.md template check passed: {args.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
