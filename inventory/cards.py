"""Per-device report cards plus a system summary card."""
from __future__ import annotations

import json
from pathlib import Path

from inventory.stamp import stamp_record
from questions.report import (
    coverage_table,
    render_coverage_markdown,
    system_coverage,
)
from dtype_matrix.report import (
    render_markdown as render_dtype_markdown,
    report_card_section as dtype_matrix_section,
    system_section as dtype_matrix_system,
)
from ai_boxes.report import (
    render_markdown as render_aibox_markdown,
    report_card_section as aibox_section,
    system_section as aibox_system,
)


SKU_FOR_ARCH = {
    "gfx1201": "gfx1201",
    "gfx1010": "gfx1010",
    "gfx1036": None,
}

COMPUTE_HEADLINE_IDS = (
    "int4_wmma_dense",
    "int8_wmma_dense",
    "fp16_wmma_dense",
    "fp16_wmma_dense_f16acc",
    "int4_swmmac_k64",
    "int8_swmmac",
    "fp16_swmmac",
    "fp8_swmmac",
    "fp8_bf8_swmmac",
    "bf8_fp8_swmmac",
    "bf8_bf8_swmmac",
    "int4_swmmac_k64_960x1",
    "int8_swmmac_960x1",
    "fp16_swmmac_960x1",
    "fp8_swmmac_960x1",
)


def _compute_headlines(sku):
    if not sku:
        return []
    try:
        import report_card
        report = report_card.build_report(sku)
    except Exception:
        return []
    wanted = set(COMPUTE_HEADLINE_IDS)
    rows = []
    for row in report.get("rows") or []:
        if row.get("id") not in wanted:
            continue
        rows.append({
            "id": row.get("id"),
            "label": row.get("label"),
            "measured": row.get("measured"),
            "unit": row.get("unit"),
            "verdict": row.get("verdict"),
            "measurement_class": row.get("measurement_class"),
            "note": row.get("note"),
        })
    return rows


def _safe_stem(stable_id):
    text = str(stable_id or "device")
    for ch in (":", "/", "\\", " "):
        text = text.replace(ch, "-")
    return text


def device_card(device):
    rec = stamp_record({
        "kind": "device_card",
        "stable_id": device.get("stable_id"),
        "class": device.get("class"),
        "status": device.get("status"),
        "status_reason": device.get("status_reason"),
        "vendor": device.get("vendor"),
        "name": device.get("name"),
        "arch": device.get("arch"),
        "pci": device.get("pci"),
        "drm_card": device.get("drm_card"),
        "hwmon": device.get("hwmon"),
        "hip_index": device.get("hip_index"),
        "vulkan_index": device.get("vulkan_index"),
        "memory": device.get("memory"),
        "driver": device.get("driver"),
        "driver_version": device.get("driver_version"),
        "adapters": device.get("adapters"),
        "aliases": device.get("aliases"),
        "classification_evidence": device.get("classification_evidence"),
        "walls": device.get("walls") or [],
        "sku_hint": SKU_FOR_ARCH.get(device.get("arch") or ""),
        "question_coverage": coverage_table(device=device),
        "dtype_matrix": dtype_matrix_section(device),
        "ai_boxes": aibox_section(device) if device.get("class") == "soc-unified" else None,
        "family": device.get("family"),
        "topology": device.get("topology"),
        "shader_engines": device.get("shader_engines"),
        "shader_arrays_per_engine": device.get("shader_arrays_per_engine"),
        "compute_units_per_shader_array": device.get(
            "compute_units_per_shader_array"),
        "enabled_cus": device.get("enabled_cus"),
    }, sclk_stamp=device.get("sclk_stamp"))
    rec["card_stem"] = _safe_stem(device.get("stable_id"))
    rec["compute"] = _compute_headlines(rec.get("sku_hint"))
    return rec


def system_card(inventory, device_cards):
    rows = []
    for card in device_cards:
        rows.append({
            "stable_id": card.get("stable_id"),
            "class": card.get("class"),
            "status": card.get("status"),
            "name": card.get("name"),
            "arch": card.get("arch"),
            "card": f"{card.get('card_stem')}.md",
        })
    rec = stamp_record({
        "kind": "system_card",
        "n_devices": len(rows),
        "devices": rows,
        "fixture": inventory.get("fixture"),
        "label": inventory.get("label"),
        "question_coverage": system_coverage(inventory),
        "dtype_matrix": dtype_matrix_system(inventory),
        "ai_boxes": aibox_system(inventory),
    }, sclk_stamp=inventory.get("sclk_stamp"))
    rec["card_stem"] = "system"
    return rec


def render_device_markdown(card):
    lines = [
        f"# Device card: {card.get('name') or card.get('stable_id')}",
        "",
        f"- stable_id: `{card.get('stable_id')}`",
        f"- class: {card.get('class')}",
        f"- status: {card.get('status')}",
        f"- vendor: {card.get('vendor')}",
        f"- arch/ISA: {card.get('arch')}",
        f"- PCI: {card.get('pci')}",
        f"- DRM: {card.get('drm_card')} / {card.get('drm_render')}",
        f"- hwmon: {card.get('hwmon')}",
        f"- HIP index: {card.get('hip_index')}",
        f"- Vulkan index: {card.get('vulkan_index')}",
        f"- memory: {(card.get('memory') or {}).get('kind')}",
        f"- driver: {card.get('driver')} {card.get('driver_version') or ''}".rstrip(),
        f"- adapters: {', '.join(card.get('adapters') or [])}",
        f"- aliases: {', '.join(card.get('aliases') or [])}",
        f"- counting_basis: {card.get('counting_basis')}",
        f"- sclk_stamp: {card.get('sclk_stamp')}",
        f"- family: {card.get('family')}",
        f"- shader engines x arrays x CUs: "
        f"{card.get('shader_engines')} x {card.get('shader_arrays_per_engine')} "
        f"x {card.get('compute_units_per_shader_array')} "
        f"(enabled CUs {card.get('enabled_cus')}; source driver, never name)",
        "",
        "Classification evidence (name strings are not used):",
    ]
    for item in card.get("classification_evidence") or []:
        lines.append(f"- {item}")
    if card.get("status") != "available":
        lines.append("")
        lines.append(
            f"Wall: {card.get('status')} — {card.get('status_reason') or ''}".rstrip())
    if card.get("compute"):
        lines.append("")
        lines.append("Compute headlines from committed records:")
        lines.append("")
        lines.append("| Row | Measured | Verdict |")
        lines.append("| --- | --- | --- |")
        for row in card["compute"]:
            measured = row.get("measured")
            unit = row.get("unit") or ""
            shown = "UNVERIFIED" if measured is None else f"{measured} {unit}".strip()
            lines.append(
                f"| {row.get('label')} | {shown} | {row.get('verdict')} |")
    if card.get("fixture"):
        lines.append("")
        lines.append("FIXTURE DATA - not a real measurement")
    coverage = card.get("question_coverage")
    if coverage:
        lines.append("")
        lines.extend(render_coverage_markdown(coverage))
    dtype_matrix = card.get("dtype_matrix")
    if dtype_matrix:
        lines.append("")
        lines.extend(render_dtype_markdown(dtype_matrix))
    ai_boxes = card.get("ai_boxes")
    if ai_boxes and ai_boxes.get("families"):
        lines.append("")
        lines.extend(render_aibox_markdown(ai_boxes))
    lines.append("")
    lines.append("BLOCKED is not a status.")
    return "\n".join(lines) + "\n"


def render_system_markdown(card):
    lines = [
        "# System summary",
        "",
        f"Devices: {card.get('n_devices')}",
        "",
        "| Chip | Class | Status | Card |",
        "| --- | --- | --- | --- |",
    ]
    for row in card.get("devices") or []:
        name = row.get("name") or row.get("stable_id")
        link = row.get("card")
        lines.append(
            f"| {name} | {row.get('class')} | {row.get('status')} | "
            f"[`{link}`]({link}) |")
    lines.append("")
    if card.get("fixture"):
        lines.append("FIXTURE DATA - not a real measurement")
        lines.append("")
    coverage = card.get("question_coverage")
    if coverage:
        lines.extend(render_coverage_markdown(coverage))
    dtype_matrix = card.get("dtype_matrix")
    if dtype_matrix:
        lines.extend(render_dtype_markdown(dtype_matrix))
    ai_boxes = card.get("ai_boxes")
    if ai_boxes and (ai_boxes.get("devices") or ai_boxes.get("families")):
        lines.extend(render_aibox_markdown(ai_boxes))
    lines.append(f"counting_basis: {card.get('counting_basis')}")
    compute_rows = []
    for device in card.get("device_cards") or []:
        for row in device.get("compute") or []:
            compute_rows.append((device.get("name"), row))
    if compute_rows:
        lines.append("")
        lines.append("Compute headlines from committed records:")
        lines.append("")
        lines.append("| Chip | Row | Measured | Verdict |")
        lines.append("| --- | --- | --- | --- |")
        for name, row in compute_rows:
            measured = row.get("measured")
            unit = row.get("unit") or ""
            shown = "UNVERIFIED" if measured is None else f"{measured} {unit}".strip()
            lines.append(
                f"| {name} | {row.get('label')} | {shown} | {row.get('verdict')} |")
    lines.append("BLOCKED is not a status.")
    return "\n".join(lines) + "\n"


def write_cards(inventory, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device_cards = [device_card(d) for d in inventory.get("devices") or []]
    written = []
    for card in device_cards:
        path = out / f"{card['card_stem']}.md"
        path.write_text(render_device_markdown(card), encoding="utf-8")
        written.append(str(path))
        (out / f"{card['card_stem']}.json").write_text(
            json.dumps(card, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = system_card(inventory, device_cards)
    summary["device_cards"] = device_cards
    sys_md = out / "system.md"
    sys_md.write_text(render_system_markdown(summary), encoding="utf-8")
    (out / "system.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    written.append(str(sys_md))
    return {"written": written, "system": summary, "devices": device_cards}
