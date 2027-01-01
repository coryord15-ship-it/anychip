#!/usr/bin/env python3
"""Generate a DRAFT LLVM Znver5 scheduling-model table from measured latencies.

Nothing is posted upstream. Without live 9900X3D measurements the draft
lists UNVERIFIED placeholders and does not invent latencies.

Usage:
  python3 gen_llvm_znver5_sched.py
  python3 gen_llvm_znver5_sched.py --from tests/fixtures/cpu_probes/smoke-host.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "upstream-drafts" / "llvm-znver5-sched"
LIVE_PATH = ROOT / "chips" / "amd" / "cpu-package-0" / "records" / "cpu_package_0" / "cpu-probes-9900x3d.json"

# LLVM main currently aliases znver5 to Znver4Model.
# Source: llvm/lib/Target/X86/X86.td
#   def : ProcModel<"znver5", Znver4Model, ProcessorFeatures.ZN5Features,
LLVM_ALIAS_NOTE = (
    "LLVM main currently maps znver5 to Znver4Model in "
    "llvm/lib/Target/X86/X86.td. This draft does not copy Znver4 numbers."
)

INSN_TO_WRITE = {
    "add_r64_r64": "WriteALU",
    "imul_r64_r64": "WriteIMul64",
    "xor_r64_r64": "WriteALU",
    "vfmadd231pd_ymm": "WriteFMA",
    "vaddpd_ymm": "WriteFAdd",
    "vfmadd231pd_zmm": "WriteFMA",
}


def load_source(path):
    if path is None:
        if LIVE_PATH.is_file():
            path = LIVE_PATH
        else:
            return None
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data


def latency_rows(data):
    rows = []
    if not data:
        return rows
    if data.get("fixture") or data.get("label") == "FIXTURE DATA":
        for item in data.get("insn") or []:
            if item.get("kind") == "latency":
                rows.append(item)
        return rows
    parsed = (((data.get("results") or {}).get("insn_lat") or {}).get("parsed")
              or {})
    for item in parsed.get("rows") or []:
        if item.get("kind") == "latency":
            rows.append(item)
    return rows


def generate(data, *, out_dir=None):
    out_dir = Path(out_dir) if out_dir else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    fixture = bool(data and (data.get("fixture") or data.get("label") == "FIXTURE DATA"))
    live = bool(data and data.get("is_9900x3d_measurement") and not fixture)
    rows = latency_rows(data) if (live or fixture) else []
    status = "FIXTURE DATA" if fixture else ("measured" if live else "UNVERIFIED")

    lines = [
        "DRAFT - NOT POSTED",
        "",
        "LLVM Znver5 scheduling-model draft generated from AnyChip CPU probes.",
        "Cory's explicit go is required before any upstream post.",
        "Nothing in this directory has been posted.",
        "",
        LLVM_ALIAS_NOTE,
        "",
        f"Source status: {status}",
    ]
    if fixture:
        lines.append(
            "Input is FIXTURE DATA. Latencies below are fixture numbers, "
            "not 9900X3D measurements."
        )
    elif not live:
        lines.append(
            "No live 9900X3D latency table is present. Every write is UNVERIFIED."
        )
    lines += [
        "",
        "Proposed TableGen fragment for llvm/lib/Target/X86/X86ScheduleZnver5.td:",
        "",
        "```tablegen",
        "// DRAFT - NOT POSTED",
        "def Znver5Model : SchedMachineModel {",
        "  let CompleteModel = 0; // incomplete until live measurements land",
        "}",
        "",
    ]
    if not rows:
        for insn, write in INSN_TO_WRITE.items():
            lines.append(
                f"// {insn}: latency UNVERIFIED (no live measurement)"
            )
            lines.append(
                f"// def : WriteRes<{write}, []> {{ let Latency = UNVERIFIED; }}"
            )
    else:
        for item in rows:
            insn = item.get("insn")
            write = INSN_TO_WRITE.get(insn, "WriteAny")
            lat = item.get("cycles_per_insn")
            tag = "FIXTURE DATA" if fixture else "measured"
            if lat is None:
                lines.append(f"// {insn}: latency UNVERIFIED")
                continue
            # TableGen Latency is an integer cycle count. Keep the exact
            # measured float in the comment; emit the rounded integer only
            # as a draft suggestion, labelled with the exact source value.
            rounded = int(round(float(lat)))
            if rounded < 1:
                rounded = 1
            lines.append(
                f"// {insn}: {tag} latency {lat} cycles/insn"
            )
            lines.append(
                f"def : WriteRes<{write}, []> {{ let Latency = {rounded}; }} "
                f"// draft from exact {lat}"
            )
    lines += ["```", ""]
    text = "\n".join(lines) + "\n"
    (out_dir / "STATUS.txt").write_text("DRAFT - NOT POSTED\n", encoding="utf-8")
    (out_dir / "README.md").write_text(text, encoding="utf-8")
    patch = [
        "DRAFT - NOT POSTED",
        "--- a/llvm/lib/Target/X86/X86.td",
        "+++ b/llvm/lib/Target/X86/X86.td",
        "@@ znver5 currently aliases Znver4Model @@",
        "-def : ProcModel<\"znver5\", Znver4Model, ProcessorFeatures.ZN5Features,",
        "+// DRAFT: point znver5 at a Znver5Model filled from measured latencies.",
        "+// def : ProcModel<\"znver5\", Znver5Model, ProcessorFeatures.ZN5Features,",
        "",
    ]
    (out_dir / "znver5-sched-draft.patch").write_text(
        "\n".join(patch), encoding="utf-8")
    record = {
        "status": "DRAFT - NOT POSTED",
        "source_status": status,
        "fixture": fixture,
        "live_9900x3d": live,
        "rows": rows,
        "out_dir": str(out_dir),
    }
    (out_dir / "numbers.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def main(argv=None):
    ap = argparse.ArgumentParser(description="DRAFT Znver5 sched model generator")
    ap.add_argument("--from", dest="source", default=None,
                    help="cpu-probes JSON (live or fixture)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    data = load_source(args.source)
    record = generate(data, out_dir=args.out)
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
