"""Propose single-setting A/B experiments from a compare report.

Writes valid suggestion entries into SETTINGS-AND-SUGGESTIONS.md under
Make suggestions (and Open proposals) so the self-evolving loop can
pick them up. Entries are proposals, not instructions. No measured
numbers are invented.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

from unit_variation.settings_parse import COMPARE_SETTING_KEYS

SETTING_TITLES = {
    "driver_stack": "driver and stack version",
    "power_limit": "power limit / undervolt / overclock",
    "memory_clocks": "memory clocks",
    "cooling": "cooling",
    "bios_firmware": "BIOS/firmware",
    "resizable_bar": "resizable BAR",
    "igpu": "iGPU enabled state",
    "env_overrides": "environment overrides such as HSA_OVERRIDE_GFX_VERSION",
    "os_kernel": "OS and kernel",
}

MAKE_HEADING = "## Make suggestions"
OPEN_HEADING = "## Open proposals"


def utc_date():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _leading_fields(report):
    scores = {key: 0.0 for key in COMPARE_SETTING_KEYS}
    unknown = {key: 0 for key in COMPARE_SETTING_KEYS}
    for group in report.get("groups") or []:
        decomp = group.get("decomposition") or {}
        for row in decomp.get("settings_explained") or []:
            field = row.get("field")
            if field in scores:
                scores[field] += float(row.get("explained_share") or 0.0)
                unknown[field] += int(row.get("n_unknown") or 0)
    ranked = sorted(scores, key=lambda k: scores[k], reverse=True)
    return ranked, scores, unknown


def propose_experiments(report, *, date=None):
    date = date or utc_date()
    chip_id = report.get("chip_id") or "unknown-chip"
    n_units = int(report.get("n_units") or 0)
    ranked, scores, unknown = _leading_fields(report)
    experiments = []

    if n_units < 2:
        experiments.append(_entry(
            title=f"Add a second anonymized unit for {chip_id}",
            date=date,
            probe=(
                f"Have a second contributor run the same {chip_id} families "
                "on a different physical unit and commit records under a "
                "new records/<unit-id>/ folder. Keep the existing unit."
            ),
            axes=f"{chip_id} / unit / settings_id",
            why=(
                f"Across-units spread is UNVERIFIED at n={n_units}. A second "
                "unit is required before settings and silicon can be separated. "
                "Correlation is not cause."
            ),
            evidence=f"anychip compare {chip_id}; n_units={n_units}",
        ))
        experiments.append(_entry(
            title=f"Record unknown settings that can change {chip_id} results",
            date=date,
            probe=(
                "Fill BIOS/firmware, power limit, memory clocks, cooling, "
                "resizable BAR, iGPU state, and env overrides on the existing "
                "settings block when those fields are unknown. Do not edit "
                "measured values."
            ),
            axes=f"{chip_id} / settings",
            why=(
                "Compare cannot attribute spread while leading settings stay "
                "unknown. Recording them does not invent measurements."
            ),
            evidence=f"SETTINGS-AND-SUGGESTIONS.md for {chip_id}",
        ))

    confirmed = {
        (pair.get("family"), pair.get("setting"))
        for pair in (report.get("controlled_ab") or [])
    }
    picked = []
    for field in ranked:
        if scores.get(field, 0) > 0 or n_units < 2 or unknown.get(field, 0) > 0:
            picked.append(field)
        if len(picked) >= 3:
            break
    if not picked:
        picked = list(COMPARE_SETTING_KEYS[:3])

    families = []
    for row in report.get("best_known") or []:
        family = row.get("family")
        if family and family not in families:
            families.append(family)
        if len(families) >= 3:
            break
    family = families[0] if families else "headline"

    for field in picked:
        already = any(setting == field for _fam, setting in confirmed)
        title_field = SETTING_TITLES.get(field, field)
        title = (
            f"A/B {title_field} on one {chip_id} unit for {family}"
        )
        experiments.append(_entry(
            title=title,
            date=date,
            probe=(
                f"On the same physical unit, run {family} twice. Change only "
                f"{title_field}. Keep every other setting fixed. Commit both "
                "runs with distinct settings_id values. Do not average the "
                "two runs into one record."
            ),
            axes=f"{chip_id} / {family} / {field}",
            why=(
                "A single-setting A/B is the only path from correlation to "
                "confirmed. "
                + (
                    "This setting already has a controlled A/B; a repeat "
                    "would check stability."
                    if already else
                    "Until that A/B exists, best-known configs stay labelled "
                    f"correlation, n={n_units}."
                )
            ),
            evidence=(
                f"anychip compare {chip_id}; leading setting {field}; "
                f"n_units={n_units}"
            ),
        ))
    return experiments


def _entry(*, title, date, probe, axes, why, evidence):
    return {
        "title": title,
        "proposer": "anychip compare",
        "date": date,
        "probe": probe,
        "axes": axes,
        "why": why,
        "phase": "15",
        "evidence": evidence,
    }


def render_entry(entry):
    title = entry["title"]
    return "\n".join([
        f"### {title}",
        "",
        f"- **Title:** {title}",
        f"- **Proposer:** {entry['proposer']}",
        f"- **Date:** {entry['date']}",
        f"- **What to probe/build/emulate:** {entry['probe']}",
        f"- **Matrix axes:** {entry['axes']}",
        f"- **Why it's valuable:** {entry['why']}",
        f"- **Which phase it fits:** {entry['phase']}",
        f"- **Evidence/links:** {entry['evidence']}",
        "",
    ])


def _ensure_section(text, heading, before_heading):
    if heading in text:
        return text
    insert = (
        f"{heading}\n\n"
        "_None yet._\n\n"
    )
    if before_heading in text:
        return text.replace(before_heading, insert + before_heading, 1)
    return text.rstrip() + "\n\n" + insert


def _replace_section_body(text, heading, body):
    pattern = re.compile(
        rf"({re.escape(heading)}\n)(.*?)(?=\n## |\Z)",
        re.S,
    )
    match = pattern.search(text)
    if not match:
        return text.rstrip() + f"\n\n{heading}\n\n{body}\n"
    return text[:match.start()] + match.group(1) + "\n" + body + "\n" + text[match.end():]


def _section_body(text, heading):
    pattern = re.compile(
        rf"{re.escape(heading)}\n(.*?)(?=\n## |\Z)",
        re.S,
    )
    match = pattern.search(text)
    return match.group(1).strip() if match else ""


def write_suggestions(path, experiments, *, also_open_proposals=True):
    path = Path(path)
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    text = _ensure_section(text, MAKE_HEADING, OPEN_HEADING)
    rendered = "\n".join(render_entry(entry) for entry in experiments).strip()
    if not rendered:
        rendered = "_None yet._"
    intro = (
        "A/B experiments proposed by `anychip compare`. Entries are "
        "proposals, not instructions. Correlation is not cause. "
        "Settings never change measured values.\n\n"
    )
    text = _replace_section_body(text, MAKE_HEADING, intro + rendered)
    if also_open_proposals:
        existing = _section_body(text, OPEN_HEADING)
        additions = []
        for entry in experiments:
            marker = f"### {entry['title']}"
            if marker not in existing and marker not in text.split(OPEN_HEADING, 1)[-1]:
                additions.append(render_entry(entry).rstrip())
        if additions:
            if existing.lower() in ("", "_none yet._", "none yet.", "none yet"):
                new_body = "\n\n".join(additions) + "\n"
            else:
                new_body = existing.rstrip() + "\n\n" + "\n\n".join(additions) + "\n"
            text = _replace_section_body(text, OPEN_HEADING, new_body)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")
    return {
        "path": str(path),
        "n_experiments": len(experiments),
        "titles": [e["title"] for e in experiments],
    }


def write_chip_suggestions(chip_id, report, *, root=None):
    from chip_layout.paths import find_chip, repo_root
    root = Path(root) if root else repo_root()
    _vendor, _cid, folder = find_chip(chip_id, root=root)
    experiments = propose_experiments(report)
    return write_suggestions(
        folder / "SETTINGS-AND-SUGGESTIONS.md", experiments)
