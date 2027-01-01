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


def parse_ideas_json(path):
    """Parse ideas.json entries: n, family, text. Does not invent tags."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        rows = data.get("ideas") or data.get("entries") or data.get("questions")
        if rows is None:
            rows = [
                value for value in data.values()
                if isinstance(value, dict) and "text" in value
            ]
    else:
        rows = data
    found = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        if row.get("n") is None or not row.get("text"):
            continue
        qid = f"{int(row['n']):04d}"
        found[qid] = str(row["text"]).strip()
    return found


def parse_ideas(path):
    """Parse numbered question text from a committed ideas markdown file."""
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
        "Real question text is not committed (ideas.json absent).",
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


_TYPE_TOKEN = re.compile(
    r"\b("
    r"fp8|e4m3fnuz|e5m2fnuz|e4m3fn|e5m2|e4m3|e3m4|e2m5|e6m1|"
    r"fp16|bf16|tf32|fp32|fp64|fp4|fp6|mxfp8|mxfp6|mxfp4|mxint8|nvfp4|"
    r"int4|int8|uint8|int16|posit8|posit16|lns16"
    r")\b",
    re.IGNORECASE,
)


def classify_applies_to(text):
    """Default all dtypes. Type-specific wording is flagged, not guessed."""
    match = _TYPE_TOKEN.search(text or "")
    if match:
        return {
            "applies_to": "review",
            "review_reason": (
                f"idea text names {match.group(1)}; review before expanding"
            ),
        }
    return {"applies_to": "all", "review_reason": None}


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
            "ideas catalog LEDGER.md is required to key the 2,000 ids"
        )
    ledger_rows = parse_ledger(ledger_path)
    if len(ledger_rows) != 2000:
        raise ValueError(
            f"ideas ledger must have 2000 rows, found {len(ledger_rows)}"
        )

    ideas = {}
    ideas_path = presence.get("ideas.json") or presence.get("fp8-2000-ideas.md")
    ideas_kind = None
    if presence.get("ideas.json"):
        ideas = parse_ideas_json(presence["ideas.json"])
        ideas_kind = "ideas.json"
    elif presence.get("fp8-2000-ideas.md"):
        ideas = parse_ideas(presence["fp8-2000-ideas.md"])
        ideas_kind = "fp8-2000-ideas.md"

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
    hand_tags = bool(tags) and len(tags) >= 2000
    derived = None
    if real_text and grid_path and not hand_tags:
        from questions.tagger import derive_tags
        tag_rows = []
        for row in ledger_rows:
            qid = row["id"]
            tag_rows.append({
                "id": qid,
                "family": row["family"],
                "text": ideas.get(qid) or "",
            })
        derived = derive_tags(tag_rows, grid_rules_path=grid_path)
        tags = dict(derived["tags"])
    if real_text and hand_tags:
        source = "committed"
        label = None
    elif derived is not None:
        source = "derived"
        label = "DERIVED"
    else:
        source = "fixture"
        label = "FIXTURE DATA"
    missing = []
    if not real_text:
        missing.append("ideas: ideas.json absent")
    if not hand_tags and derived is None:
        missing.append(f"per-id tags: {len(tags)}/2000")
    if derived is not None:
        for miss in derived["mismatches"]:
            missing.append(
                f"tag mismatch {miss['tag']}: derived {miss['derived']} "
                f"vs designed {miss['designed']}"
            )

    profiles, registry = _registry_profiles(registry)
    questions = []
    for row in ledger_rows:
        qid = row["id"]
        tag = tags.get(qid) or fixture_tags[qid]
        tag_label = "DERIVED" if derived is not None else (
            "committed" if hand_tags else "FIXTURE DATA")
        if qid in ideas:
            text = ideas[qid]
            text_source = ideas_kind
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
            "tag_label": tag_label,
            "text": text,
            "text_source": text_source,
            "campaign_status": row["campaign_status"],
            "batch_pointer": row["batch_pointer"],
            "ledger_text": row["ledger_text"],
        }
        applicability, notes = _applicability_map(question, profiles)
        question["applicability"] = applicability
        question["adaptation_notes"] = notes
        question.update(classify_applies_to(text))
        questions.append(question)

    tag_counts = {tag: 0 for tag in TAGS}
    for question in questions:
        tag_counts[question["tag"]] = tag_counts.get(question["tag"], 0) + 1

    return {
        "source": source,
        "label": label,
        "fixture": source == "fixture",
        "missing": missing,
        "n_ideas": len(ideas),
        "n_per_id_tags": len(tags) if hand_tags else 0,
        "tag_provenance": None if derived is None else {
            "label": derived["label"],
            "tagger_version": derived["tagger_version"],
            "grid_rules_sha256": derived["grid_rules_sha256"],
            "derived_counts": derived["derived_counts"],
            "designed_counts": derived["designed_counts"],
            "mismatches": derived["mismatches"],
        },
        "n_review": sum(1 for q in questions if q.get("applies_to") == "review"),
        "review_ids": [q["id"] for q in questions if q.get("applies_to") == "review"],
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
