"""CI checks for chips/** data. Same validator as `anychip validate`."""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

from chip_layout.paths import iter_chip_dirs, repo_root, sanitize_unit_id
from chip_layout.settings import SETTINGS_FIELDS
from trust.counting import COUNTING_BASIS, validate_throughput_record
from unit_variation.privacy import (
    scan_public_blob,
    scan_public_text,
    scan_unit_id,
)

PCI_ID_RE = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{4}$")
REQUIRED_NEW = (
    "id",
    "sclk_stamp",
    "attribution",
    "config",
    "measurement_class",
    "counting_basis",
    "source_commit",
    "settings_id",
)


def _read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _git_show(root, spec):
    try:
        out = subprocess.check_output(
            ["git", "show", spec], cwd=str(root), stderr=subprocess.DEVNULL)
        return out.decode("utf-8")
    except (subprocess.CalledProcessError, OSError):
        return None


def _walk_measured(obj, path, out):
    if isinstance(obj, dict):
        if "measured" in obj and obj.get("measured") is not None:
            out.append((path, obj.get("measured"), obj.get("superseded_by")))
        for key, value in obj.items():
            _walk_measured(value, f"{path}.{key}" if path else key, out)
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            _walk_measured(item, f"{path}[{i}]", out)


def _legacy_record(record):
    return bool(record.get("legacy") or record.get("migrated"))


def validate_record(record, *, path, chip_id, unit_folder, folder_ids):
    problems = []
    warnings = []
    if not isinstance(record, dict):
        return [f"{path}: record is not an object"], warnings
    if _legacy_record(record):
        return problems, warnings
    for field in REQUIRED_NEW:
        if field not in record or record.get(field) in (None, ""):
            problems.append(f"{path}: missing required field {field}")
    basis = record.get("counting_basis")
    if basis and "tops_v1" not in str(basis) and basis != COUNTING_BASIS:
        problems.append(f"{path}: counting_basis must state tops_v1")
    problems.extend(validate_throughput_record(record, path=path))
    rec_chip = record.get("chip_id") or record.get("device") or record.get("gfx")
    if rec_chip and chip_id not in str(rec_chip) and str(rec_chip) not in folder_ids:
        problems.append(
            f"{path}: folder {chip_id} does not match record id {rec_chip}")
    rec_unit = record.get("unit_id")
    if rec_unit and sanitize_unit_id(rec_unit) != unit_folder:
        problems.append(
            f"{path}: unit folder {unit_folder} does not match unit_id {rec_unit}")
    problems.extend(scan_public_blob(record, path=path))
    if rec_unit:
        problems.extend(scan_unit_id(rec_unit, path=f"{path}.unit_id"))
    attr = record.get("attribution")
    if isinstance(attr, dict):
        pci = attr.get("pci")
        hwmon = attr.get("hwmon")
        source = attr.get("source") or attr.get("pci_source") or attr.get("hwmon_source")
        if not (pci or hwmon or source):
            problems.append(f"{path}: attribution needs a PCI or hwmon source")
    elif attr in (None, ""):
        pass
    else:
        problems.append(f"{path}: attribution must be an object")
    return problems, warnings


def _chip_identity_keys(folder, profile):
    keys = {folder.name}
    if profile:
        if profile.get("device"):
            keys.add(str(profile["device"]))
        ident = profile.get("identity") or {}
        if ident.get("chip_id"):
            keys.add(str(ident["chip_id"]))
        pci = ident.get("pci_id") or profile.get("pci_id")
        if pci:
            keys.add(str(pci))
    readme = folder / "README.md"
    if readme.is_file():
        text = readme.read_text(encoding="utf-8")
        for match in re.findall(r"gfx[0-9a-z]+", text):
            keys.add(match)
        for match in re.findall(r"\b[0-9a-f]{4}:[0-9a-f]{4}\b", text):
            keys.add(match)
    return keys


def validate_chip_folder(folder, *, root, base_ref=None):
    problems = []
    warnings = []
    folder = Path(folder)
    chip_id = folder.name
    vendor = folder.parent.name
    profile = None
    profile_path = folder / "profile.json"
    if not profile_path.is_file():
        problems.append(f"{vendor}/{chip_id}: profile.json missing")
    else:
        try:
            profile = _read_json(profile_path)
        except json.JSONDecodeError as exc:
            problems.append(f"{vendor}/{chip_id}: profile.json invalid JSON ({exc})")
    for required in ("README.md", "findings.json", "SETTINGS-AND-SUGGESTIONS.md"):
        if not (folder / required).is_file():
            problems.append(f"{vendor}/{chip_id}: {required} missing")
    findings_path = folder / "findings.json"
    if findings_path.is_file():
        try:
            findings = _read_json(findings_path)
            if findings.get("chip_id") not in (None, chip_id):
                problems.append(
                    f"{vendor}/{chip_id}: findings.json chip_id mismatch")
        except json.JSONDecodeError as exc:
            problems.append(f"{vendor}/{chip_id}: findings.json invalid JSON ({exc})")
    folder_ids = _chip_identity_keys(folder, profile or {})
    if chip_id not in folder_ids and not any(chip_id in k for k in folder_ids):
        # folder name should appear in README or profile device
        readme = folder / "README.md"
        if readme.is_file() and chip_id not in readme.read_text(encoding="utf-8"):
            problems.append(
                f"{vendor}/{chip_id}: folder name does not match IDs inside records")
    record_ids = {}
    records_dir = folder / "records"
    measured_values = []
    if records_dir.is_dir():
        for unit in sorted(p for p in records_dir.iterdir() if p.is_dir()):
            problems.extend(scan_unit_id(unit.name, path=f"{vendor}/{chip_id}/records/{unit.name}"))
            for rec_path in sorted(unit.rglob("*.json")):
                rel = rec_path.relative_to(root)
                try:
                    data = _read_json(rec_path)
                except json.JSONDecodeError as exc:
                    problems.append(f"{rel}: invalid JSON ({exc})")
                    continue
                problems.extend(scan_public_blob(data, path=str(rel)))
                records = []
                if isinstance(data, list):
                    records = data
                elif isinstance(data, dict) and isinstance(data.get("records"), list):
                    records = data["records"]
                elif isinstance(data, dict) and data.get("id"):
                    records = [data]
                for i, record in enumerate(records):
                    rpath = f"{rel}[{i}]" if len(records) > 1 or isinstance(data, list) else str(rel)
                    rid = record.get("id") if isinstance(record, dict) else None
                    if rid:
                        if rid in record_ids:
                            problems.append(
                                f"duplicate record id {rid} ({record_ids[rid]} and {rpath})")
                        record_ids[rid] = rpath
                    p, w = validate_record(
                        record, path=rpath, chip_id=chip_id,
                        unit_folder=unit.name, folder_ids=folder_ids)
                    problems.extend(p)
                    warnings.extend(w)
                    if isinstance(record, dict) and record.get("measured") is not None:
                        measured_values.append(record.get("measured"))
    if profile:
        _walk_measured(profile, f"{vendor}/{chip_id}/profile.json", [])
    if base_ref and profile_path.is_file():
        rel = str(profile_path.relative_to(root))
        old_text = _git_show(root, f"{base_ref}:{rel}")
        if old_text:
            try:
                old = json.loads(old_text)
            except json.JSONDecodeError:
                old = None
            if isinstance(old, dict) and isinstance(profile, dict):
                old_vals = []
                new_vals = []
                _walk_measured(old, "old", old_vals)
                _walk_measured(profile, "new", new_vals)
                old_map = {p.replace("old", "new", 1): (v, s) for p, v, s in old_vals}
                new_map = {p: (v, s) for p, v, s in new_vals}
                for key, (old_v, _s) in old_map.items():
                    if key not in new_map:
                        continue
                    new_v, super_ptr = new_map[key]
                    if new_v != old_v and not super_ptr:
                        problems.append(
                            f"{rel}: measured value changed without supersede "
                            f"at {key}: {old_v} -> {new_v}")
    return problems, warnings


def duplicate_chip_folders(root):
    problems = []
    seen_gfx = {}
    seen_pci = {}
    for vendor, chip_id, folder in iter_chip_dirs(root):
        keys = _chip_identity_keys(folder, {})
        profile_path = folder / "profile.json"
        profile = _read_json(profile_path) if profile_path.is_file() else {}
        keys |= _chip_identity_keys(folder, profile)
        gfx = [k for k in keys if str(k).startswith("gfx")]
        pci = [k for k in keys if PCI_ID_RE.match(str(k))]
        ident = (profile.get("identity") or {})
        if ident.get("pci_id"):
            pci.append(ident["pci_id"])
        for g in gfx:
            prev = seen_gfx.get(g)
            here = f"{vendor}/{chip_id}"
            if prev and prev != here:
                problems.append(
                    f"duplicate chip: {here} and {prev} share gfx target {g}")
            seen_gfx[g] = here
        for p in pci:
            prev = seen_pci.get(p)
            here = f"{vendor}/{chip_id}"
            if prev and prev != here:
                problems.append(
                    f"duplicate chip: {here} and {prev} share PCI ID {p}")
            seen_pci[p] = here
    return problems


def outlier_warnings(root):
    warnings = []
    by_key = {}
    for vendor, chip_id, folder in iter_chip_dirs(root):
        records_dir = folder / "records"
        if not records_dir.is_dir():
            continue
        for unit in records_dir.iterdir():
            if not unit.is_dir():
                continue
            for rec_path in unit.rglob("*.json"):
                try:
                    data = _read_json(rec_path)
                except (OSError, json.JSONDecodeError):
                    continue
                records = data if isinstance(data, list) else (
                    data.get("records") if isinstance(data, dict) else None)
                if not isinstance(records, list):
                    if isinstance(data, dict) and data.get("measured") is not None:
                        records = [data]
                    else:
                        continue
                for record in records:
                    if not isinstance(record, dict):
                        continue
                    value = record.get("measured")
                    try:
                        number = float(value)
                    except (TypeError, ValueError):
                        continue
                    key = (chip_id, record.get("family") or record.get("column") or record.get("id"))
                    by_key.setdefault(key, []).append(number)
    for key, values in by_key.items():
        if len(values) < 2:
            continue
        mid = sorted(values)[len(values) // 2]
        if not mid:
            continue
        for value in values:
            if abs(value - mid) / abs(mid) > 0.20:
                warnings.append(
                    f"outlier warning {key}: {value} vs median {mid} (warn only)")
    return warnings


def validate_tree(root=None, *, chip=None, base_ref=None):
    root = Path(root) if root else repo_root()
    problems = []
    warnings = []
    targets = []
    if chip:
        from chip_layout.paths import find_chip
        _v, _c, folder = find_chip(chip, root=root)
        targets = [folder]
    else:
        targets = [folder for _v, _c, folder in iter_chip_dirs(root)]
    for folder in targets:
        p, w = validate_chip_folder(folder, root=root, base_ref=base_ref)
        problems.extend(p)
        warnings.extend(w)
        settings = folder / "SETTINGS-AND-SUGGESTIONS.md"
        if settings.is_file():
            problems.extend(_validate_settings_path(settings))
            problems.extend(scan_public_text(
                settings.read_text(encoding="utf-8"),
                path=str(settings.relative_to(root))))
        readme = folder / "README.md"
        if readme.is_file():
            problems.extend(scan_public_text(
                readme.read_text(encoding="utf-8"),
                path=str(readme.relative_to(root))))
    problems.extend(duplicate_chip_folders(root))
    warnings.extend(outlier_warnings(root))
    return {
        "ok": not problems,
        "problems": problems,
        "warnings": warnings,
    }


def _validate_settings_path(path):
    # Local import to avoid a package cycle; validator lives in scripts/.
    import importlib.util
    script = repo_root() / "scripts" / "validate_suggestions.py"
    spec = importlib.util.spec_from_file_location("validate_suggestions", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if hasattr(mod, "validate_settings_path"):
        return mod.validate_settings_path(path)
    return []


def main(argv=None):
    import argparse
    import sys
    ap = argparse.ArgumentParser(prog="anychip validate")
    ap.add_argument("chip", nargs="?", default=None,
                    help="chips/<vendor>/<chip-id> or chip-id")
    ap.add_argument("--base", default=None, help="git base ref for value-change check")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    chip = args.chip
    if chip and chip.startswith("chips/"):
        chip = Path(chip).name
    report = validate_tree(chip=chip, base_ref=args.base or os.environ.get("ANYCHIP_VALIDATE_BASE"))
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        for warn in report["warnings"]:
            print(f"warning: {warn}")
        if report["problems"]:
            print("data-validate failed:")
            for problem in report["problems"]:
                print(f"  - {problem}")
        else:
            print("data-validate passed")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
