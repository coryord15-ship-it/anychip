#!/usr/bin/env python3
"""CPU probe harness for Phase 7.

Battery families the scheduler can order, compiled and run through the
Phase 1 CPU adapter:

  insn_lat, cache_lat, membw, c2c_lat, avx512_cost, boost_wake,
  mitigation_cost

Smoke mode is the CI path: short iteration counts, generic x86 Linux.
Live mode is the owner's 9900X3D step. Fixture files are labelled
FIXTURE DATA and are never treated as 9900X3D measurements. Rows
without live data stay UNVERIFIED. BLOCKED is not a status.

Usage:
  python3 cpu_probe.py --smoke --out /tmp/cpu-smoke
  python3 cpu_probe.py --live --out /tmp/cpu-live
  python3 cpu_probe.py --list-families
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from adapters.cpu import CpuAdapter
from adapters.base import read_text

ROOT = Path(__file__).resolve().parent
PROBE_DIR = ROOT / "cpu_probes"
ERRATA_PATH = ROOT / "specs" / "cpu-errata-9900x3d.json"
LIVE_RESULT_PATH = ROOT / "chips" / "amd" / "cpu-package-0" / "records" / "cpu_package_0" / "cpu-probes-9900x3d.json"
VULN_DIR = Path("/sys/devices/system/cpu/vulnerabilities")

CPU_PROBE_FAMILIES = (
    "insn_lat",
    "cache_lat",
    "membw",
    "c2c_lat",
    "avx512_cost",
    "boost_wake",
    "mitigation_cost",
)

SMOKE_CACHE_BYTES = (32768,)
LIVE_CACHE_BYTES = (
    4096, 32768, 262144, 1048576, 8388608,
    33554432, 67108864, 100663296, 134217728,
)

PROBE_CFLAGS = {
    "insn_lat": ["-O2", "-std=c11", "-mavx2", "-mfma"],
    "cache_lat": ["-O2", "-std=c11"],
    "membw": ["-O2", "-std=c11"],
    "c2c_lat": ["-O2", "-std=c11", "-pthread"],
    "avx512_cost": ["-O2", "-std=c11", "-mavx2", "-mfma"],
    "boost_wake": ["-O2", "-std=c11", "-mavx2", "-mfma"],
    "mitigation_cost": ["-O2", "-std=c11"],
}


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def host_cpu_name():
    text = read_text("/proc/cpuinfo") or ""
    for line in text.splitlines():
        if line.lower().startswith("model name") or line.lower().startswith("cpu model"):
            return line.split(":", 1)[-1].strip()
    return platform.processor() or platform.machine() or "unknown"


def is_9900x3d_host(name=None):
    name = name if name is not None else host_cpu_name()
    return "9900X3D" in (name or "").upper().replace(" ", "")


def load_errata(root=None):
    path = Path(root) / "specs" / "cpu-errata-9900x3d.json" if root else ERRATA_PATH
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if data.get("status") not in ("UNVERIFIED", "MATCH", "MISSES"):
        data["status"] = "UNVERIFIED"
    if "BLOCKED" in json.dumps(data):
        raise ValueError("BLOCKED leaked into errata catalog")
    return data


def read_mitigations():
    """Current mitigation state from sysfs. Missing files are walls."""
    rec = {
        "source": str(VULN_DIR),
        "entries": {},
        "walls": [],
        "platform": sys.platform,
    }
    if not sys.platform.startswith("linux"):
        rec["walls"].append({
            "status": "wall",
            "reason": f"mitigation sysfs is a Linux path; platform is {sys.platform!r}",
            "path": str(VULN_DIR),
        })
        return rec
    if not VULN_DIR.is_dir():
        rec["walls"].append({
            "status": "wall",
            "reason": "vulnerabilities directory missing",
            "path": str(VULN_DIR),
        })
        return rec
    try:
        names = sorted(os.listdir(VULN_DIR))
    except OSError as exc:
        rec["walls"].append({
            "status": "wall",
            "reason": str(exc),
            "path": str(VULN_DIR),
        })
        return rec
    for name in names:
        path = VULN_DIR / name
        text = read_text(str(path))
        rec["entries"][name] = text.strip() if text else None
    return rec


def _parse_size_kb(text):
    if not text:
        return None
    raw = text.strip().upper()
    try:
        if raw.endswith("K"):
            return int(raw[:-1])
        if raw.endswith("M"):
            return int(raw[:-1]) * 1024
        return int(raw) // 1024
    except ValueError:
        return None


def read_ccd_topology():
    """Group logical CPUs by shared L3. Linux sysfs; otherwise a wall."""
    rec = {"source": "/sys/devices/system/cpu", "ccds": [], "walls": []}
    cpu_root = Path("/sys/devices/system/cpu")
    if not sys.platform.startswith("linux") or not cpu_root.is_dir():
        rec["walls"].append({
            "status": "wall",
            "reason": "CCD topology needs Linux sysfs cache maps",
            "path": str(cpu_root),
        })
        return rec
    seen = {}
    try:
        cpu_dirs = sorted(
            p for p in cpu_root.iterdir()
            if p.name.startswith("cpu") and p.name[3:].isdigit()
        )
    except OSError as exc:
        rec["walls"].append({"status": "wall", "reason": str(exc),
                             "path": str(cpu_root)})
        return rec
    for cpu_dir in cpu_dirs:
        index3 = cpu_dir / "cache" / "index3"
        shared = read_text(str(index3 / "shared_cpu_list"))
        size = read_text(str(index3 / "size"))
        if not shared:
            continue
        key = shared.strip()
        if key in seen:
            continue
        cpus = []
        for part in key.split(","):
            part = part.strip()
            if "-" in part:
                a, b = part.split("-", 1)
                cpus.extend(range(int(a), int(b) + 1))
            elif part.isdigit():
                cpus.append(int(part))
        seen[key] = {
            "id": f"l3:{key}",
            "shared_cpu_list": key,
            "cpus": cpus,
            "l3_kb": _parse_size_kb(size),
            "l3_size_text": size.strip() if size else None,
        }
    rec["ccds"] = list(seen.values())
    sizes = [c["l3_kb"] for c in rec["ccds"] if c.get("l3_kb") is not None]
    if len(rec["ccds"]) >= 2 and sizes and max(sizes) != min(sizes):
        vmax = max(sizes)
        for ccd in rec["ccds"]:
            if ccd.get("l3_kb") == vmax:
                ccd["role"] = "vcache"
            else:
                ccd["role"] = "standard"
    else:
        for ccd in rec["ccds"]:
            ccd["role"] = "UNVERIFIED"
        if rec["ccds"]:
            rec["walls"].append({
                "status": "wall",
                "reason": "L3 sizes do not distinguish a V-Cache CCD from a standard CCD",
                "path": "cache/index3/size",
            })
    return rec


def clock_file_for(cpu):
    path = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq")
    return str(path) if path.is_file() else None


def cpu_probe_cells():
    """Cells the battery scheduler can order."""
    cells = []
    for family in CPU_PROBE_FAMILIES:
        cells.append({
            "id": f"cpu/{family}",
            "format": "cpu",
            "family": family,
            "size": 0,
            "layout": "host",
            "kind": "cpu_probe",
            "run_path": "native",
        })
    return cells


def _parse_json_stdout(text):
    text = (text or "").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                return None
        return None


def compile_and_run_family(adapter, family, argv, timeout=60):
    src = PROBE_DIR / f"{family}.c"
    if not src.is_file():
        return {
            "status": "wall",
            "family": family,
            "reason": f"missing source {src}",
        }
    rec = adapter.compile_and_run_probe(
        "cpu:0",
        source_paths=[str(src)],
        cflags=PROBE_CFLAGS.get(family) or ["-O2", "-std=c11"],
        argv=argv,
        timeout=timeout,
        include_dirs=[str(PROBE_DIR)],
    )
    rec["family"] = family
    stdout = ((rec.get("probe") or {}).get("stdout")
              if rec.get("status") == "ok" else rec.get("reason"))
    parsed = _parse_json_stdout(
        (rec.get("probe") or {}).get("stdout") if rec.get("status") == "ok" else "")
    rec["parsed"] = parsed
    rec["stdout"] = stdout
    return rec


def _clock_args(cpu):
    path = clock_file_for(cpu)
    return ["--clock-file", path] if path else []


def run_families(*, mode="smoke", adapter=None, families=None):
    adapter = adapter or CpuAdapter()
    families = tuple(families) if families else CPU_PROBE_FAMILIES
    smoke = mode != "live"
    host = host_cpu_name()
    topology = read_ccd_topology()
    mitigations = read_mitigations()
    errata = load_errata()
    timeout = 30 if smoke else 180
    flag = ["--smoke"] if smoke else []
    results = {}

    cpu0 = 0
    insn = compile_and_run_family(
        adapter, "insn_lat", flag + ["--cpu", str(cpu0)], timeout=timeout)
    results["insn_lat"] = insn

    cache_bytes = SMOKE_CACHE_BYTES if smoke else LIVE_CACHE_BYTES
    cache_rows = []
    ccd_targets = topology.get("ccds") or [{"cpus": [0], "role": "UNVERIFIED",
                                            "id": "cpu0"}]
    if smoke:
        ccd_targets = ccd_targets[:1]
    for ccd in ccd_targets:
        cpu = (ccd.get("cpus") or [0])[0]
        for nbytes in cache_bytes:
            rec = compile_and_run_family(
                adapter, "cache_lat",
                flag + ["--cpu", str(cpu), "--bytes", str(nbytes)],
                timeout=timeout)
            rec["ccd"] = ccd.get("id")
            rec["role"] = ccd.get("role")
            rec["bytes"] = nbytes
            cache_rows.append(rec)
    results["cache_lat"] = cache_rows

    bw_bytes = 262144 if smoke else 67108864
    bw_rows = []
    for ccd in ccd_targets:
        cpu = (ccd.get("cpus") or [0])[0]
        rec = compile_and_run_family(
            adapter, "membw",
            flag + ["--cpu", str(cpu), "--bytes", str(bw_bytes)],
            timeout=timeout)
        rec["ccd"] = ccd.get("id")
        rec["role"] = ccd.get("role")
        bw_rows.append(rec)
    results["membw"] = bw_rows

    ncpu = os.cpu_count() or 1
    cpu_b = 1 if ncpu > 1 else 0
    results["c2c_lat"] = compile_and_run_family(
        adapter, "c2c_lat",
        flag + ["--cpu-a", "0", "--cpu-b", str(cpu_b)],
        timeout=timeout)
    if not smoke and topology.get("ccds") and len(topology["ccds"]) >= 2:
        a = (topology["ccds"][0].get("cpus") or [0])[0]
        b = (topology["ccds"][1].get("cpus") or [0])[0]
        results["c2c_lat_cross_ccd"] = compile_and_run_family(
            adapter, "c2c_lat",
            ["--cpu-a", str(a), "--cpu-b", str(b)],
            timeout=timeout)

    results["avx512_cost"] = compile_and_run_family(
        adapter, "avx512_cost",
        flag + ["--cpu", str(cpu0)] + _clock_args(cpu0),
        timeout=timeout)
    results["boost_wake"] = compile_and_run_family(
        adapter, "boost_wake",
        flag + ["--cpu", str(cpu0)] + _clock_args(cpu0),
        timeout=timeout)
    results["mitigation_cost"] = compile_and_run_family(
        adapter, "mitigation_cost",
        flag + ["--cpu", str(cpu0)],
        timeout=timeout)

    live_sku = (mode == "live") and is_9900x3d_host(host)
    report = {
        "schema": 1,
        "generated": utc_now(),
        "mode": mode,
        "label": "LIVE" if live_sku else ("SMOKE" if smoke else "LIVE-HOST"),
        "fixture": False,
        "is_9900x3d_measurement": bool(live_sku),
        "host_cpu": host,
        "platform": sys.platform,
        "families": list(families),
        "topology": topology,
        "mitigations": mitigations,
        "errata": errata,
        "results": results,
        "ccd_comparison": build_ccd_comparison(topology, cache_rows, bw_rows),
        "scheduler_hint": None,
        "note": (
            "Live 9900X3D measurements require --live on a host whose "
            "cpuinfo names the 9900X3D. Smoke and other-host runs are "
            "not 9900X3D measurements."
        ),
    }
    report["scheduler_hint"] = scheduler_hint_from(report)
    if "BLOCKED" in json.dumps(report):
        raise ValueError("BLOCKED leaked into CPU probe report")
    return report


def _parsed_ok(rec):
    if not rec or rec.get("status") != "ok":
        return None
    parsed = rec.get("parsed")
    if not parsed or parsed.get("status") == "wall":
        return None
    return parsed


def build_ccd_comparison(topology, cache_rows, bw_rows):
    layout = {
        "layout": "vcache_vs_standard",
        "vcache_ccd": None,
        "standard_ccd": None,
        "status": "UNVERIFIED",
    }
    by_role = {"vcache": None, "standard": None}
    for ccd in topology.get("ccds") or []:
        role = ccd.get("role")
        if role in by_role and by_role[role] is None:
            by_role[role] = {
                "id": ccd.get("id"),
                "l3_kb": ccd.get("l3_kb"),
                "cpus": ccd.get("cpus"),
                "pointer_chase_ns": {},
                "copy_gbs": None,
            }
    for rec in cache_rows:
        parsed = _parsed_ok(rec)
        role = rec.get("role")
        if parsed and role in by_role and by_role[role] is not None:
            by_role[role]["pointer_chase_ns"][str(rec.get("bytes"))] = parsed.get(
                "ns_per_load")
    for rec in bw_rows:
        parsed = _parsed_ok(rec)
        role = rec.get("role")
        if parsed and role in by_role and by_role[role] is not None:
            by_role[role]["copy_gbs"] = parsed.get("copy_gbs")
    layout["vcache_ccd"] = by_role["vcache"]
    layout["standard_ccd"] = by_role["standard"]
    if by_role["vcache"] and by_role["standard"]:
        layout["status"] = "measured"
    return layout


def scheduler_hint_from(report):
    """Recommend a CCD pin from measurements. No live data -> UNVERIFIED."""
    hint = {
        "games": "UNVERIFIED",
        "ai": "UNVERIFIED",
        "status": "UNVERIFIED",
        "note": "No live CCD comparison on a 9900X3D; pin recommendation stays UNVERIFIED.",
    }
    if report.get("fixture") or report.get("label") == "FIXTURE DATA":
        hint["note"] = "FIXTURE DATA — not a scheduling recommendation for any chip."
        hint["status"] = "FIXTURE DATA"
        return hint
    if not report.get("is_9900x3d_measurement"):
        hint["note"] = (
            "Host is not a live 9900X3D measurement "
            f"({report.get('host_cpu')!r}, mode={report.get('mode')}). "
            "Pin recommendation stays UNVERIFIED."
        )
        return hint
    cmp_ = report.get("ccd_comparison") or {}
    v = cmp_.get("vcache_ccd") or {}
    s = cmp_.get("standard_ccd") or {}
    v_lat = (v.get("pointer_chase_ns") or {})
    s_lat = (s.get("pointer_chase_ns") or {})
    # Prefer the largest working set both sides measured.
    keys = sorted(set(v_lat) & set(s_lat), key=lambda x: int(x))
    if not keys:
        return hint
    key = keys[-1]
    v_ns = v_lat.get(key)
    s_ns = s_lat.get(key)
    if v_ns is None or s_ns is None:
        return hint
    if v_ns < s_ns:
        hint["games"] = (
            f"pin cache-sensitive games to V-Cache CCD {v.get('id')} "
            f"(pointer-chase {v_ns} ns vs {s_ns} ns at {key} bytes)"
        )
    elif s_ns < v_ns:
        hint["games"] = (
            f"pin cache-sensitive games to standard CCD {s.get('id')} "
            f"(pointer-chase {s_ns} ns vs {v_ns} ns at {key} bytes)"
        )
    else:
        hint["games"] = (
            f"pointer-chase equal at {key} bytes ({v_ns} ns); CCD pin UNVERIFIED"
        )
    v_bw = v.get("copy_gbs")
    s_bw = s.get("copy_gbs")
    if v_bw is not None and s_bw is not None:
        if s_bw > v_bw:
            hint["ai"] = (
                f"pin bandwidth-heavy AI to standard CCD {s.get('id')} "
                f"(copy {s_bw} GB/s vs {v_bw} GB/s)"
            )
        elif v_bw > s_bw:
            hint["ai"] = (
                f"pin bandwidth-heavy AI to V-Cache CCD {v.get('id')} "
                f"(copy {v_bw} GB/s vs {s_bw} GB/s)"
            )
        else:
            hint["ai"] = f"copy bandwidth equal ({v_bw} GB/s); CCD pin UNVERIFIED"
    hint["status"] = "measured"
    hint["note"] = "Generated from live 9900X3D CCD measurements in this run."
    return hint


def compare_mitigation_runs(a, b):
    """Compare two recorded mitigation-cost runs. Exact deltas only."""
    out = {
        "status": "UNVERIFIED",
        "deltas": {},
        "mitigations_a": (a or {}).get("mitigations"),
        "mitigations_b": (b or {}).get("mitigations"),
    }
    pa = _parsed_ok(((a or {}).get("results") or {}).get("mitigation_cost"))
    pb = _parsed_ok(((b or {}).get("results") or {}).get("mitigation_cost"))
    if not pa or not pb:
        out["note"] = "one or both runs lack mitigation_cost timings"
        return out
    for key in ("syscall_ns", "indirect_ns", "index_ns"):
        if pa.get(key) is None or pb.get(key) is None:
            continue
        out["deltas"][key] = {
            "a": pa[key],
            "b": pb[key],
            "b_minus_a": pb[key] - pa[key],
        }
    out["status"] = "measured" if out["deltas"] else "UNVERIFIED"
    return out


def load_live_results(root=None):
    path = Path(root) / "chips" / "amd" / "cpu-package-0" / "records" / "cpu_package_0" / "cpu-probes-9900x3d.json" if root else LIVE_RESULT_PATH
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if data.get("fixture") or data.get("label") == "FIXTURE DATA":
        return None
    if not data.get("is_9900x3d_measurement"):
        return None
    return data


def unverified_ccd_section():
    return {
        "layout": "vcache_vs_standard",
        "status": "UNVERIFIED",
        "vcache_ccd": {
            "id": None,
            "l3_kb": None,
            "pointer_chase_ns": {},
            "copy_gbs": None,
        },
        "standard_ccd": {
            "id": None,
            "l3_kb": None,
            "pointer_chase_ns": {},
            "copy_gbs": None,
        },
        "note": (
            "Live 9900X3D CCD measurements are the owner's step. "
            "No live result file is present. Rows stay UNVERIFIED. "
            "Fixture data is not used as a measurement."
        ),
    }


def report_card_cpu_probes(root=None):
    """Section payload for the 9900X3D report card."""
    root = Path(root) if root else ROOT
    live = load_live_results(root)
    errata = load_errata(root)
    section = {
        "title": "CPU probes / CCD comparison",
        "families": list(CPU_PROBE_FAMILIES),
        "errata": errata,
        "live": bool(live),
        "ccd_comparison": unverified_ccd_section(),
        "scheduler_hint": {
            "games": "UNVERIFIED",
            "ai": "UNVERIFIED",
            "status": "UNVERIFIED",
            "note": "No live 9900X3D measurement file.",
        },
        "rows": [],
    }
    metrics = (
        ("insn_lat", "Instruction latency/throughput tables"),
        ("cache_lat", "Cache / memory pointer-chase latency"),
        ("membw", "Memory bandwidth per CCD"),
        ("c2c_lat", "Core-to-core latency map"),
        ("avx512_cost", "AVX-512 cost and clock offset"),
        ("boost_wake", "Wake latency, clock ramp, sustained clocks"),
        ("mitigation_cost", "Security-mitigation cost per workload"),
        ("errata", "Known errata from cited AMD revision guides"),
    )
    if live:
        section["ccd_comparison"] = live.get("ccd_comparison") or unverified_ccd_section()
        section["scheduler_hint"] = live.get("scheduler_hint") or section["scheduler_hint"]
        section["evidence"] = "chips/amd/cpu-package-0/records/cpu_package_0/cpu-probes-9900x3d.json"
    for row_id, label in metrics:
        measured = None
        evidence = None
        note = "No live 9900X3D measurement. Left UNVERIFIED."
        if row_id == "errata":
            note = errata.get("note")
            evidence = "specs/cpu-errata-9900x3d.json"
        elif live:
            measured = "live"
            evidence = "chips/amd/cpu-package-0/records/cpu_package_0/cpu-probes-9900x3d.json"
            note = "Live 9900X3D probe record."
        section["rows"].append({
            "id": row_id,
            "label": label,
            "measured": measured,
            "verdict": "UNVERIFIED" if measured is None else "UNVERIFIED",
            "evidence": evidence,
            "note": note,
        })
        # Measured probe tables are not claimed-vs-measured SKU peaks, so
        # the report-card verdict stays UNVERIFIED even when a live file
        # exists; the CCD layout still shows the measured numbers.
        if live and row_id != "errata":
            section["rows"][-1]["measured"] = "see CCD comparison / live record"
            section["rows"][-1]["note"] = (
                "Live record present. Claimed SKU peaks for these probe "
                "rows are unpublished, so the verdict stays UNVERIFIED."
            )
    return section


def write_outputs(report, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "cpu-probes.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
    hint = out / "scheduler-hint.json"
    hint.write_text(json.dumps(report.get("scheduler_hint") or {}, indent=2,
                               sort_keys=True) + "\n", encoding="utf-8")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description="AnyChip CPU probes (Phase 7)")
    ap.add_argument("--smoke", action="store_true",
                    help="short CI/host smoke run (default)")
    ap.add_argument("--live", action="store_true",
                    help="full owner run; 9900X3D label only if cpuinfo matches")
    ap.add_argument("--out", default=None, help="write JSON results here")
    ap.add_argument("--list-families", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--compare-mitigations", nargs=2, metavar=("A", "B"),
                    help="compare two recorded cpu-probes.json files")
    ap.add_argument("--device", default=None,
                    help="inventory stable id or alias (cpu)")
    ap.add_argument("--class", dest="device_class", default=None)
    ap.add_argument("--system", action="store_true")
    ap.add_argument("--fixtures", default=None,
                    help="inventory fixture JSON")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if args.device or args.device_class or args.system or args.dry_run:
        from inventory.collect import collect_inventory
        from inventory.run import plan_runs
        from inventory.select import resolve_selection
        inventory = collect_inventory(fixtures=args.fixtures)
        selection = resolve_selection(
            inventory,
            device=args.device or (None if args.system or args.device_class else "cpu"),
            device_class=args.device_class,
            system=args.system)
        plan = plan_runs(inventory, selection, dry_run=True)
        print(json.dumps(plan, indent=2, sort_keys=True, default=str))
        return 0
    if args.list_families:
        if args.json:
            print(json.dumps({
                "schema": "anychip.cpu-probe.families.v1",
                "families": list(CPU_PROBE_FAMILIES),
            }, indent=2, sort_keys=True))
            return 0
        for name in CPU_PROBE_FAMILIES:
            print(name)
        return 0
    if args.compare_mitigations:
        a = json.loads(Path(args.compare_mitigations[0]).read_text(encoding="utf-8"))
        b = json.loads(Path(args.compare_mitigations[1]).read_text(encoding="utf-8"))
        print(json.dumps(compare_mitigation_runs(a, b), indent=2, sort_keys=True))
        return 0
    mode = "live" if args.live else "smoke"
    report = run_families(mode=mode)
    if args.out:
        write_outputs(report, args.out)
    if args.json or not args.out:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"wrote {args.out}/cpu-probes.json")
        print(f"host={report['host_cpu']} mode={report['mode']} "
              f"9900X3D_measurement={report['is_9900x3d_measurement']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
