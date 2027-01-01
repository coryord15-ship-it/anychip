"""Deterministic GRID-RULES tagger. Tags are DERIVED, never hand-assigned.

Family rules apply exactly. Content rules quote the GRID-RULES sentence
they implement. Counts are reported against the designed counts; a
mismatch is listed and is not forced to match.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

from questions.rules import DESIGNED_TAG_COUNTS, TAGS

TAGGER_VERSION = "grid-rules-tagger.v1"

# Quoted from GRID-RULES.md section 1.
ROLE_QUOTE = (
    "ROLE | 250 | Layer-5 legs (all of SERVE 90, TRAIN 110, MODEL 50)"
)
SCALEQ_QUOTE = (
    "SCALEQ | 103 | Scale-mechanics questions (the SCALE family core)"
)
HOME_QUOTE = (
    "HOME | 87 | FP8-definitional: questions about the e4m3/e5m2 code "
    "space itself, split choice at 8 bits, FNUZ semantics, scales stored "
    "in FP8/E8M0. These stay home."
)
FLOATSPEC_QUOTE = (
    "FLOATSPEC | 82 | Float-specials semantics (NaN payloads, Inf, "
    "subnormals, flush behaviour): floats only."
)
BLOCK_QUOTE = (
    "BLOCK | 48 | Block-scale mechanics (knee block size, block amax "
    "poisoning, shared-scale failure modes)"
)
CORE_QUOTE = (
    "CORE | 1,430 | Format-generic: error statistics, distribution "
    "behaviour, lane/layout/state/environment facts, conversion "
    "behaviour, determinism"
)

ROLE_FAMILIES = frozenset({"SERVE", "TRAIN", "MODEL"})

# Content patterns implement the quoted sentences. They are the rule,
# not a hidden judgment and not a count target.
HOME_RE = re.compile(
    r"\b(e4m3|e5m2|fnuz|e8m0|256 codes|code space|8-bit split|8 bit split)\b",
    re.IGNORECASE,
)
FLOATSPEC_RE = re.compile(
    r"\b(nan|payload|infinity|\binf\b|subnormal|flush)\b",
    re.IGNORECASE,
)
BLOCK_RE = re.compile(
    r"\b(block size|block-size|knee|amax poison|shared[- ]scale|"
    r"shared exponent|block amax)\b",
    re.IGNORECASE,
)
SCALEQ_RE = re.compile(
    r"\b(scale|scales|scaling|amax|granularity)\b",
    re.IGNORECASE,
)


def grid_rules_sha(path):
    data = Path(path).read_bytes()
    return hashlib.sha256(data).hexdigest()


def classify_one(family, text):
    """Return (tag, rule_id) for one idea. Exactly one primary class."""
    family = (family or "").upper()
    text = text or ""
    if family in ROLE_FAMILIES:
        return "ROLE", "role-family-exact"
    if HOME_RE.search(text):
        return "HOME", "home-content"
    if FLOATSPEC_RE.search(text):
        return "FLOATSPEC", "floatspec-content"
    if BLOCK_RE.search(text):
        return "BLOCK", "block-content"
    if family == "SCALE" and SCALEQ_RE.search(text):
        return "SCALEQ", "scaleq-family-core"
    return "CORE", "core-remainder"


def derive_tags(rows, *, grid_rules_path):
    """Tag every row. rows need id, family, and text."""
    tags = {}
    provenance = {}
    for row in rows:
        tag, rule_id = classify_one(row.get("family"), row.get("text"))
        tags[row["id"]] = tag
        provenance[row["id"]] = rule_id
    counts = {tag: 0 for tag in TAGS}
    for tag in tags.values():
        counts[tag] = counts.get(tag, 0) + 1
    mismatches = []
    for tag in TAGS:
        designed = DESIGNED_TAG_COUNTS[tag]
        derived = counts.get(tag, 0)
        if derived != designed:
            mismatches.append({
                "tag": tag,
                "derived": derived,
                "designed": designed,
            })
    sha = grid_rules_sha(grid_rules_path) if grid_rules_path else None
    return {
        "label": "DERIVED",
        "tagger_version": TAGGER_VERSION,
        "grid_rules_sha256": sha,
        "tags": tags,
        "provenance": provenance,
        "derived_counts": counts,
        "designed_counts": dict(DESIGNED_TAG_COUNTS),
        "mismatches": mismatches,
        "quotes": {
            "ROLE": ROLE_QUOTE,
            "SCALEQ": SCALEQ_QUOTE,
            "HOME": HOME_QUOTE,
            "FLOATSPEC": FLOATSPEC_QUOTE,
            "BLOCK": BLOCK_QUOTE,
            "CORE": CORE_QUOTE,
        },
    }
