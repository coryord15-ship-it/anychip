"""Resolve unknown identity keys against allowlisted sources.

Provenance of a lookup is always 'looked-up'. Driver-reported
hardware facts win on conflict, and the conflict is flagged.
The resolver never auto-pushes. Proposed table updates go to
--propose-out for a PR diff.
"""
from __future__ import annotations

import json
from pathlib import Path

from ids.sources import (
    load_allowlist,
    load_known,
    load_snapshot,
    search_snapshot,
    source_allowed,
    utc_date,
)

PLATFORM_FOR_KEY = {
    "pci_id": "amd_gpu",
    "gfx_target": "amd_gpu",
    "cpuid_family_model": "amd_cpu",
    "cuda_compute_capability": "nvidia",
    "hw_model": "apple_silicon",
    "chip_brand": "apple_silicon",
    "ioreg_gpu_cores": "apple_silicon",
    "ane_presence": "apple_silicon",
    "metal_gpu_family": "apple_silicon",
    "dt_compatible": "qualcomm_adreno_hexagon",
    "gpu_id_register": "qualcomm_adreno_hexagon",
    "isa_string": "riscv",
    "marchid": "riscv",
    "mimpid": "riscv",
    "ro_soc_model": "android",
    "ro_soc_manufacturer": "android",
}


def _norm_pci(value):
    text = str(value or "").strip().lower().replace("0x", "")
    if ":" not in text and len(text) == 8:
        text = text[:4] + ":" + text[4:]
    return text


def parse_query(text):
    if isinstance(text, dict):
        return dict(text)
    # Split on commas that start another key=value pair. Commas inside
    # values (Mac15,9 or qcom,adreno-730) stay in the value.
    raw = str(text or "")
    tokens = []
    current = ""
    i = 0
    while i < len(raw):
        if raw[i] == "," and i + 1 < len(raw):
            rest = raw[i + 1:]
            head = rest.split(",", 1)[0]
            if "=" in head:
                tokens.append(current)
                current = ""
                i += 1
                continue
        current += raw[i]
        i += 1
    if current:
        tokens.append(current)
    out = {}
    for part in tokens:
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"query part needs key=value: {part}")
        key, _, value = part.partition("=")
        out[key.strip()] = value.strip()
    return out


def _platform_for(query, platform=None):
    if platform:
        return platform
    for key in query:
        if key in PLATFORM_FOR_KEY:
            # PCI can be NVIDIA or Intel; caller may override.
            if key == "pci_id":
                pci = _norm_pci(query[key])
                if pci.startswith("10de:"):
                    return "nvidia"
                if pci.startswith("8086:"):
                    return "intel_gpu_npu"
            if key in ("dt_compatible", "gpu_id_register"):
                blob = str(query[key]).lower()
                if "mali" in blob or "arm," in blob:
                    return "arm_mali"
            return PLATFORM_FOR_KEY[key]
    return "linux_pci"


def _needles(query):
    needles = []
    for key, value in query.items():
        needles.append(str(value))
        if key == "pci_id":
            pci = _norm_pci(value)
            needles.append(pci)
            needles.append(pci.replace(":", ""))
            if ":" in pci:
                needles.append(pci.split(":", 1)[1])
    return needles


def lookup_sources(query, *, platform, allowlist, fixtures=None, offline=True):
    if not offline:
        # Live network lookup is the owner step. This tree still
        # records the attempt and does not invent matches.
        return [], {
            "status": "wall",
            "reason": (
                "live network lookup is the owner step; "
                "re-run with --offline --fixtures in CI"
            ),
        }
    plat = (allowlist.get("platforms") or {}).get(platform) or {}
    hits = []
    for source_id in plat.get("sources") or []:
        if not source_allowed(allowlist, platform, source_id):
            continue
        try:
            snap = load_snapshot(source_id, allowlist=allowlist, fixtures=fixtures)
        except (FileNotFoundError, ValueError):
            continue
        matched = None
        for needle in _needles(query):
            matched = search_snapshot(snap, needle)
            if matched:
                break
        if not matched:
            continue
        hits.append({
            "source_id": source_id,
            "source_url": snap["url"],
            "retrieval_date": snap["retrieval_date"],
            "matched_text": matched,
            "provenance": "looked-up",
            "fixture": True,
            "label": snap.get("label"),
        })
    return hits, None


def hardware_conflict(hardware, lookup_name):
    if not hardware or not lookup_name:
        return None
    hw = str(hardware).strip().lower()
    looked = str(lookup_name).strip().lower()
    if hw and looked and hw != looked and hw not in looked and looked not in hw:
        return {
            "conflict": True,
            "winner": "hardware",
            "hardware": hardware,
            "looked_up": lookup_name,
            "note": "hardware facts win on conflict",
        }
    return None


def resolve_query(query, *, platform=None, fixtures=None, offline=True,
                  hardware_facts=None, allowlist=None):
    query = parse_query(query)
    allowlist = allowlist or load_allowlist()
    platform = _platform_for(query, platform)
    hits, wall = lookup_sources(
        query, platform=platform, allowlist=allowlist,
        fixtures=fixtures, offline=offline)
    hardware_facts = hardware_facts or {}
    lookup_name = None
    if hits:
        lookup_name = hits[0]["matched_text"]
    conflict = hardware_conflict(
        hardware_facts.get("name") or hardware_facts.get("arch"),
        lookup_name)
    result = {
        "query": query,
        "platform": platform,
        "hits": hits,
        "n_hits": len(hits),
        "provenance": "looked-up" if hits else None,
        "hardware_facts": hardware_facts,
        "conflict": conflict,
        "wall": wall,
        "retrieval_date": utc_date(),
        "offline": bool(offline),
        "verification": "UNVERIFIED",
    }
    if hardware_facts:
        result["resolved_name"] = (
            hardware_facts.get("name") or hardware_facts.get("arch")
        )
        result["name_provenance"] = "driver-reported"
    elif hits:
        result["resolved_name"] = lookup_name
        result["name_provenance"] = "looked-up"
    else:
        result["resolved_name"] = None
        result["name_provenance"] = None
    blob = json.dumps(result)
    if "BLOCKED" in blob:
        raise ValueError("BLOCKED leaked into resolver result")
    return result


def propose_table(results, *, known=None):
    known = known or load_known()
    proposed = json.loads(json.dumps(known))
    existing = {
        (row.get("pci_id"), row.get("gfx_target"), row.get("key_type"))
        for row in (proposed.get("devices") or []) + (proposed.get("pending") or [])
    }
    added = []
    for result in results:
        query = result.get("query") or {}
        key = (
            _norm_pci(query.get("pci_id")) if query.get("pci_id") else None,
            query.get("gfx_target"),
            next(iter(query), None),
        )
        if key in existing:
            continue
        if not result.get("hits"):
            continue
        row = {
            "key_type": next(iter(query), None),
            "platform": result.get("platform"),
            "query": query,
            "status": "proposed",
            "provenance": "looked-up",
            "hits": result.get("hits"),
            "performance": None,
            "note": "Proposed by ids resolve. Review as a PR diff. Never auto-pushed.",
        }
        proposed.setdefault("proposed", []).append(row)
        added.append(row)
    proposed["never_auto_push"] = True
    return proposed, added


def write_proposal(proposed, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(proposed, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
    return path


def resolve_inventory(inventory, *, fixtures=None, offline=True):
    results = []
    known = load_known()
    known_pci = {
        _norm_pci(row.get("pci_id"))
        for row in (known.get("devices") or []) + (known.get("pending") or [])
        if row.get("pci_id")
    }
    for dev in (inventory or {}).get("devices") or []:
        vid = str(dev.get("vendor_id") or "").lower().replace("0x", "")
        did = str(dev.get("device_id") or "").lower().replace("0x", "")
        query = {}
        if vid and did and not did.startswith("fixture"):
            query["pci_id"] = f"{vid}:{did}"
        if dev.get("arch"):
            query["gfx_target"] = dev.get("arch")
        if not query:
            continue
        pci = query.get("pci_id")
        unknown = (pci and pci not in known_pci) or (
            str(dev.get("family") or "") == "unknown family"
        )
        if not unknown and pci in known_pci:
            continue
        hardware = {
            "name": dev.get("name"),
            "arch": dev.get("arch"),
            "class": dev.get("class"),
        }
        results.append(resolve_query(
            query, fixtures=fixtures, offline=offline,
            hardware_facts=hardware))
    return results
