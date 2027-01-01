"""Load one record per question: id, family, tag, text, applicability.

Committed catalog files win when present. Otherwise the loader builds
FIXTURE DATA from the committed FP8 ledger ids/families plus the
fixture GRID-RULES mapping. Real question text is never invented.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import dtype_registry

from questions.paths import catalog_presence, fixture_dir, repo_root
from questions.rules import (
    DESIGNED_TAG_COUNTS,
    TAGS,
    assign_fixture_tags,
    format_profile,
    question_applies,
)

LEDGER_LINE = re.compile(
    r"^(\d{4})\s*\|\s*([A-Z]+)\s*\|\s*([A-Z0-9-]+)\s*\|\s*(.*)$"
)
IDEA_LINE = re.compile(
    r"^(?:#+\s*)?(?:Q)?(\d{1,4})(?:\s*[|:.)-]\s*|\s+)(.+)$"
)
BATCH_POINTER = re.compile(
    r"^session \d+ .+ batch - fp8run-.+\.md$"
)
TAG_COUNT_LINE = re.compile(
    r"\b(CORE|ROLE|SCALEQ|HOME|FLOATSPEC|BLOCK)\b[^\d]{0,12}(\d[\d,]*)",
    re.IGNORECASE,
)
ID_TAG_LINE = re.compile(
    r"^(\d{1,4})\s*[|:]\s*(CORE|ROLE|SCALEQ|HOME|FLOATSPEC|BLOCK)\b",
    re.IGNORECASE,
)

FP8_LEDGER_STATUSES = (
    "QUEUED", "RUNNING", "DONE", "ANSWERED", "BLOCKED", "NOT-RUNNABLE",
)


def parse_ledger(path):
    rows = []
    text = Path(path).read_text(encoding="utf-8")
    for line in text.splitlines():
        match = LEDGER_LINE.match(line.strip())
        if not match:
            continue
        qid, family, status, rest = match.groups()
        rows.append({
            "id": qid,
            "family": family,
            "campaign_status": status,
            "ledger_text": rest,
            "batch_pointer": bool(BATCH_POINTER.match(rest.strip())),
        })
    return rows


def parse_ideas(path):
    """Parse numbered question text from a committed ideas file."""
    found = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw or raw.startswith("#") and not re.match(r"^#+\s*\d", raw):
            if raw.startswith("#"):
                continue
        match = IDEA_LINE.match(raw)
        if not match:
            continue
        qid = f"{int(match.group(1)):04d}"
        text = match.group(2).strip()
        if text:
            found[qid] = text
    return found


def parse_grid_rules(path):
    """Parse tags from a committed GRID-RULES.md.

    Accepts per-id lines (`0001 | CORE`) and, when those are absent,
    returns designed counts only so the fixture mapping can fill tags.
    """
    text = Path(path).read_text(encoding="utf-8")
    by_id = {}
    counts = {}
    for line in text.splitlines():
        match = ID_TAG_LINE.match(line.strip())
        if match:
            by_id[f"{int(match.group(1)):04d}"] = match.group(2).upper()
            continue
        match = TAG_COUNT_LINE.search(line)
        if match:
            tag = match.group(1).upper()
            counts[tag] = int(match.group(2).replace(",", ""))
    return {"by_id": by_id, "counts": counts, "text": text}


def parse_fp8run_texts(paths):
    """Best-effort question text from committed fp8run write-ups."""
    found = {}
    heading = re.compile(
        r"^#+\s*(?:Q)?(\d{1,4})\b[:.\s-]*(.*)$"
    )
    for path in paths:
        current = None
        buf = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            match = heading.match(line.strip())
            if match:
                if current and current not in found and buf:
                    found[current] = " ".join(buf).strip()
                current = f"{int(match.group(1)):04d}"
                rest = match.group(2).strip()
                buf = [rest] if rest else []
                continue
            if current and line.strip() and not line.startswith("#"):
                if len(buf) < 3:
                    buf.append(line.strip())
        if current and current not in found and buf:
            found[current] = " ".join(buf).strip()
    return found


def _fixture_text(row):
    bits = [
        "FIXTURE DATA:",
        f"question {row['id']}",
        f"family {row['family']}.",
        "Real question text is not committed (fp8-2000-ideas.md absent).",
    ]
    if row.get("batch_pointer"):
        bits.append(
            "Committed ledger row holds only a batch pointer; "
            "the write-up file is not in this tree."
        )
    return " ".join(bits)


def _registry_profiles(registry=None):
    if registry is None:
        registry = dtype_registry.load_registry()
    return [format_profile(entry) for entry in registry["types"]], registry


def _applicability_map(question, profiles):
    mapping = {}
    notes = {}
    for profile in profiles:
        mode, note = question_applies(question, profile)
        if mode:
            mapping[profile["name"]] = mode
            if note:
                notes[profile["name"]] = note
    return mapping, notes


def load_catalog(*, root=None, registry=None):
    """Return the question catalog.

    Each question: id, family, tag, text, applicability (per format).
    """
    root = Path(root) if root else repo_root()
    presence = catalog_presence(root)
    ledger_path = presence["ledger"]
    if not presence["ledger_present"]:
        raise FileNotFoundError(
            "campaigns/fp8-2000/LEDGER.md is required to key the 2,000 ids"
        )
    ledger_rows = parse_ledger(ledger_path)
    if len(ledger_rows) != 2000:
        raise ValueError(
            f"FP8 ledger must have 2000 rows, found {len(ledger_rows)}"
        )

    ideas = {}
    ideas_path = presence["fp8-2000-ideas.md"]
    if ideas_path:
        ideas = parse_ideas(ideas_path)

    run_texts = {}
    if presence["fp8run"]:
        run_texts = parse_fp8run_texts(presence["fp8run"])

    tags = {}
    grid_path = presence["GRID-RULES.md"]
    grid_info = None
    if grid_path:
        grid_info = parse_grid_rules(grid_path)
        tags = dict(grid_info["by_id"])

    fixture_tags = assign_fixture_tags(ledger_rows)
    real_text = bool(ideas)
    real_tags = bool(tags) and len(tags) >= 2000
    source = "committed" if (real_text and real_tags) else "fixture"
    label = None if source == "committed" else "FIXTURE DATA"

    profiles, registry = _registry_profiles(registry)
    questions = []
    for row in ledger_rows:
        qid = row["id"]
        tag = tags.get(qid) or fixture_tags[qid]
        if qid in ideas:
            text = ideas[qid]
            text_source = "fp8-2000-ideas.md"
        elif qid in run_texts:
            text = run_texts[qid]
            text_source = "fp8run"
        else:
            text = _fixture_text(row)
            text_source = "fixture"
        question = {
            "id": qid,
            "family": row["family"],
            "tag": tag,
            "text": text,
            "text_source": text_source,
            "campaign_status": row["campaign_status"],
            "batch_pointer": row["batch_pointer"],
            "ledger_text": row["ledger_text"],
        }
        applicability, notes = _applicability_map(question, profiles)
        question["applicability"] = applicability
        question["adaptation_notes"] = notes
        questions.append(question)

    tag_counts = {tag: 0 for tag in TAGS}
    for question in questions:
        tag_counts[question["tag"]] = tag_counts.get(question["tag"], 0) + 1

    return {
        "source": source,
        "label": label,
        "fixture": source != "committed",
        "n": len(questions),
        "questions": questions,
        "tag_counts": tag_counts,
        "designed_tag_counts": dict(DESIGNED_TAG_COUNTS),
        "batch_pointer_rows": sum(1 for q in questions if q["batch_pointer"]),
        "files": {
            "ledger": str(ledger_path),
            "ideas": str(ideas_path) if ideas_path else None,
            "grid_rules": str(grid_path) if grid_path else None,
            "format_roster": (
                str(presence["FORMAT-ROSTER.md"])
                if presence["FORMAT-ROSTER.md"] else None
            ),
            "queue": str(presence["QUEUE.md"]) if presence["QUEUE.md"] else None,
            "fp8run": [str(p) for p in presence["fp8run"]],
            "fixture_dir": str(fixture_dir(root)),
        },
        "n_formats": len(profiles),
        "formats": [p["name"] for p in profiles],
    }


def catalog_index(catalog=None):
    catalog = catalog or load_catalog()
    return {q["id"]: q for q in catalog["questions"]}


def write_catalog_json(catalog, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(catalog)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
    return path
