#!/usr/bin/env python3
"""isa_diff.py - compare the ISA of two AMDGPU code objects (item 9).

Why: when hipBLASLt (or any library) picks a different kernel than the
proven winner for a shape, the first question is *what actually differs
in the shipped code* -- not a guess from kernel names. This tool diffs
two code objects (or two saved llvm-objdump text dumps) at instruction
level:

  * per-mnemonic histogram (count in A, count in B, delta)
  * full-instruction histogram (mnemonic + operands, so a register or
    immediate change is visible even when the mnemonic is unchanged)
  * coarse category totals (MFMA/matrix, VALU, SALU, VMEM, LDS/DS,
    SMEM, branch, wait/other) from mnemonic prefixes
  * mnemonic-sequence similarity (difflib ratio over the mnemonic
    stream) -- 1.0 only when the streams are identical
  * a plain verdict: IDENTICAL / SAME-MNEMONICS / DIFFERENT

Inputs may be:
  * a saved `llvm-objdump -d` text dump (parsed directly), or
  * a binary code object (.co/.o/.so/.hsaco) -- llvm-objdump is run
    on it (searched on PATH, then /usr/lib/llvm-*/bin, then --objdump).

Nothing here claims *why* one kernel is faster; it reports what the
code contains, exactly as disassembled. Performance claims still rest
on same-session benchmarks only.

Stdlib only. Usage:
  isa_diff.py <a> <b> [--json] [--objdump <path>] [--fail-on-diff]

Exit codes: 0 diff computed (and, with --fail-on-diff, inputs are
instruction-identical), 1 --fail-on-diff and inputs differ,
2 bad input / disassembly failed.
"""
import argparse
import difflib
import glob
import json
import os
import re
import subprocess
import sys
from collections import Counter

# llvm-objdump -d line, e.g.:
#        0: 00 00 84 b8   s_mov_b32 s0, 0
#   or:  0000000000000010 <label>:   (a header, not an instruction)
INSTR_RE = re.compile(
    r"^\s*[0-9a-fA-F]+:\s+(?:[0-9a-fA-F]{2,}[ \t]+)+([a-z][a-z0-9_.]*)\b[ \t]*(.*?)\s*$")
# Fallback for dumps stripped of the byte column:
#        0: s_mov_b32 s0, 0
INSTR_NOBYTES_RE = re.compile(
    r"^\s*[0-9a-fA-F]+:\s+([a-z][a-z0-9_.]*)\b[ \t]*(.*?)\s*$")
LABEL_RE = re.compile(r"^[0-9a-fA-F]+\s+<(.+)>:\s*$")
# ROCm llvm-objdump style (verified on the box Dec 11, 2026 against the
# real gfx1201 Tensile kernels): no address/byte column at all -- the
# instruction is a tab-indented mnemonic line and the address+encoding
# ride in a trailing // comment, e.g.:
#   <TAB>s_load_b32 s20, s[0:1], 0x0    // 000000020400: F4000500 F8000000
INSTR_BARE_RE = re.compile(r"^\s+([a-z][a-z0-9_.]*)(?:[ \t]+(.*?))?\s*$")


def categorize(mnemonic):
    m = mnemonic.lower()
    if m.startswith(("v_mfma", "v_mmac", "v_wmma", "v_smfmac", "v_swmmac")):
        return "matrix"
    if m.startswith(("buffer_", "global_", "flat_", "image_")) or "_buffer" in m or m.startswith("tbuffer_"):
        return "vmem"
    if m.startswith(("ds_",)):
        return "lds"
    if m.startswith(("s_load", "s_store", "s_buffer")):
        return "smem"
    if m.startswith(("s_branch", "s_cbranch", "s_setpc", "s_swappc", "s_call")) or m == "s_endpgm":
        return "branch"
    if m.startswith("s_"):
        return "salu"
    if m.startswith(("v_",)):
        return "valu"
    return "other"


def parse_objdump_text(text):
    """Parse llvm-objdump -d output -> dict with the instruction stream.

    Returns {count, mnemonics: [...], instructions: [...], labels: [...]}.
    Comment text after ';' or '//' on an instruction line is dropped so a
    re-disassembly with different annotations does not fake a diff.
    """
    mnemonics, instructions, labels = [], [], []
    for line in text.splitlines():
        lab = LABEL_RE.match(line.strip())
        if lab:
            labels.append(lab.group(1))
            continue
        mm = INSTR_RE.match(line) or INSTR_NOBYTES_RE.match(line) or INSTR_BARE_RE.match(line)
        if not mm:
            continue
        mnemonic = mm.group(1).lower()
        operands = mm.group(2) or ""
        operands = operands.split(";", 1)[0].split("//", 1)[0].strip()
        operands = re.sub(r"\s+", " ", operands)
        mnemonics.append(mnemonic)
        instructions.append(mnemonic + ((" " + operands) if operands else ""))
    return {"count": len(mnemonics), "mnemonics": mnemonics,
            "instructions": instructions, "labels": labels}


def find_objdump(explicit=None):
    if explicit:
        return explicit if os.path.isfile(explicit) else None
    import shutil
    p = shutil.which("llvm-objdump")
    if p:
        return p
    for cand in sorted(glob.glob("/usr/lib/llvm-*/bin/llvm-objdump"), reverse=True):
        if os.access(cand, os.X_OK):
            return cand
    for cand in ("/opt/rocm/llvm/bin/llvm-objdump", "/opt/rocm/bin/llvm-objdump"):
        if os.access(cand, os.X_OK):
            return cand
    return None


def looks_like_dump(text):
    return ("Disassembly of section" in text or "<" in text
            or INSTR_RE.search(text) is not None or INSTR_NOBYTES_RE.search(text) is not None)


def detect_bundle_format(raw):
    """Known non-ELF container magics that llvm-objdump cannot read.

    ROCm 7.x hipBLASLt TensileLibrary .co files start with 'CCOB'
    (Clang Code Object Bundle, verified on the box Dec 11, 2026
    against ROCm 7.2.4 gfx1201 files): stock and ROCm llvm-objdump 22
    both reject them ('not recognized as a valid object file'), as
    does roc-obj-extract. They need a CCOB extraction step before any
    ISA diff -- reporting that precisely beats a generic objdump
    failure that looks like a corrupt file.
    """
    if raw[:4] == b"CCOB":
        return "CCOB (Clang Code Object Bundle, ROCm Tensile .co)"
    return None


def _stream_from_bytes(raw, objdump=None, source="bytes"):
    """Disassemble one binary payload (ELF code object) via llvm-objdump."""
    tool = find_objdump(objdump)
    if not tool:
        raise ValueError(f"{source} is binary and llvm-objdump was not found")
    import tempfile
    fd, tmp = tempfile.mkstemp(suffix=".co")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
        proc = subprocess.run([tool, "-d", tmp], capture_output=True, text=True, timeout=300)
    finally:
        os.unlink(tmp)
    if proc.returncode != 0:
        raise ValueError(f"llvm-objdump failed on {source}: {(proc.stderr or proc.stdout).strip()[:300]}")
    return parse_objdump_text(proc.stdout)


def _stream_from_ccob(raw, path, objdump=None):
    """Extract a CCOB bundle and merge the instruction streams of its entries.

    ELF entries go through llvm-objdump; text-dump entries are parsed
    directly; zero-size and unrecognized entries are skipped. Any
    extraction failure, or a bundle with no disassemblable entry, is a
    ValueError naming CCOB -- never a silent empty stream.
    """
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import ccob_extract
        _header, entries = ccob_extract.extract(raw)
    except Exception as e:
        raise ValueError(
            f"{path} is a CCOB (Clang Code Object Bundle, ROCm Tensile .co): "
            f"extraction failed: {e}")
    merged = {"count": 0, "mnemonics": [], "instructions": [], "labels": []}
    for entry in entries:
        data = entry["data"]
        if entry["size"] == 0 or not data:
            continue
        if data[:4] == b"\x7fELF":
            sub = _stream_from_bytes(data, objdump, source=f"{path} entry {entry['id']!r}")
        else:
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                continue
            if not looks_like_dump(text):
                continue
            sub = parse_objdump_text(text)
        merged["mnemonics"].extend(sub["mnemonics"])
        merged["instructions"].extend(sub["instructions"])
        merged["labels"].extend(f"{entry['id']}:{lab}" for lab in sub["labels"])
    merged["count"] = len(merged["mnemonics"])
    if merged["count"] == 0:
        raise ValueError(
            f"{path} is a CCOB (Clang Code Object Bundle, ROCm Tensile .co): "
            "extraction produced no disassemblable entries")
    return merged


def load_stream(path, objdump=None):
    """Load one input as a parsed instruction stream.

    Text dumps are parsed directly; anything else is treated as a
    binary code object and disassembled with llvm-objdump. CCOB
    bundles (ROCm 7.x Tensile .co files) are extracted first via
    ccob_extract and their entries' streams merged.
    Raises ValueError with a plain reason on any failure -- a failed
    disassembly is an error, never an empty (== identical) stream.
    """
    if not os.path.isfile(path):
        raise ValueError(f"no such file: {path}")
    with open(path, "rb") as fh:
        raw = fh.read()
    try:
        text = raw.decode("utf-8")
        is_text = looks_like_dump(text)
    except UnicodeDecodeError:
        text, is_text = None, False
    if is_text:
        stream = parse_objdump_text(text)
    elif detect_bundle_format(raw):
        stream = _stream_from_ccob(raw, path, objdump)
    else:
        stream = _stream_from_bytes(raw, objdump, source=path)
    if stream["count"] == 0:
        raise ValueError(f"no instructions parsed from {path} (empty or unrecognized input)")
    return stream


# Matrix-instruction families, counted separately in every summary.
# The distinction that matters (learned Jan 1, 2027, the INT4 lesson):
# an instruction family's presence in a compiled code object is the
# COMPILER-ACCEPTED side of the record; whether any shipped library
# will ever emit or expose it is the LIBRARY-EXPOSED side, and the two
# routinely disagree (gfx1201's IU4 WMMA: compiler-accepted, present
# in hand-built code objects, exposed by no library). isa_diff reports
# the accepted side - what the code in front of it contains. Exposure
# verdicts live in the profile/campaign records, not here.
ISA_FAMILIES = ("v_mfma", "v_mmac", "v_wmma", "v_smfmac", "v_swmmac")


def isa_families(mnemonics):
    """Per-family matrix-instruction counts for one stream."""
    out = {}
    for fam in ISA_FAMILIES:
        n = sum(1 for m in mnemonics if m.startswith(fam))
        if n:
            out[fam] = n
    return out


def summarize(stream):
    hist = Counter(stream["mnemonics"])
    cats = Counter(categorize(m) for m in stream["mnemonics"])
    return {"count": stream["count"], "unique_mnemonics": len(hist),
            "histogram": dict(hist), "categories": dict(cats),
            "isa_families": isa_families(stream["mnemonics"]),
            "labels": stream["labels"]}


def diff_streams(a, b):
    """Diff two parsed streams. Pure function -- the test surface."""
    ha, hb = Counter(a["mnemonics"]), Counter(b["mnemonics"])
    mnemonic_rows = []
    for m in sorted(set(ha) | set(hb)):
        if ha.get(m, 0) != hb.get(m, 0):
            mnemonic_rows.append({"mnemonic": m, "a": ha.get(m, 0), "b": hb.get(m, 0),
                                  "delta": hb.get(m, 0) - ha.get(m, 0)})
    ia, ib = Counter(a["instructions"]), Counter(b["instructions"])
    instruction_rows = []
    for ins in sorted(set(ia) | set(ib)):
        if ia.get(ins, 0) != ib.get(ins, 0):
            instruction_rows.append({"instruction": ins, "a": ia.get(ins, 0),
                                     "b": ib.get(ins, 0), "delta": ib.get(ins, 0) - ia.get(ins, 0)})
    ca = Counter(categorize(m) for m in a["mnemonics"])
    cb = Counter(categorize(m) for m in b["mnemonics"])
    category_rows = {c: {"a": ca.get(c, 0), "b": cb.get(c, 0), "delta": cb.get(c, 0) - ca.get(c, 0)}
                     for c in sorted(set(ca) | set(cb)) if ca.get(c, 0) != cb.get(c, 0)}
    # SequenceMatcher is quadratic-ish on huge streams: the real
    # gfx1201 Tensile entries carry ~10^5-10^6 instructions and a
    # sequence ratio did not finish inside a 900 s box-job window
    # (Dec 11, 2026). Above 100k total instructions, fall back to a
    # multiset (Sorensen-Dice) similarity over mnemonic counts --
    # still 1.0 iff the mnemonic multisets match, labelled honestly
    # via similarity_method instead of pretending it is a sequence ratio.
    total = len(a["mnemonics"]) + len(b["mnemonics"])
    if total <= 100_000:
        ratio = difflib.SequenceMatcher(None, a["mnemonics"], b["mnemonics"], autojunk=False).ratio()
        sim_method = "sequence"
    else:
        overlap = sum((ha & hb).values())
        ratio = (2.0 * overlap / total) if total else 1.0
        sim_method = "multiset-dice-large-stream"
    if a["instructions"] == b["instructions"]:
        verdict = "IDENTICAL"
    elif a["mnemonics"] == b["mnemonics"]:
        verdict = "SAME-MNEMONICS"  # same opcode stream, operands differ
    else:
        verdict = "DIFFERENT"
    return {"verdict": verdict,
            "a": summarize(a), "b": summarize(b),
            "mnemonic_sequence_similarity": round(ratio, 6),
            "similarity_method": sim_method,
            "mnemonic_deltas": mnemonic_rows,
            "instruction_deltas": instruction_rows,
            "category_deltas": category_rows,
            "only_in_a": sorted(set(ha) - set(hb)),
            "only_in_b": sorted(set(hb) - set(ha))}


def diff_files(path_a, path_b, objdump=None):
    return diff_streams(load_stream(path_a, objdump), load_stream(path_b, objdump))


def render_text(d, name_a, name_b):
    out = [f"ISA diff: {name_a}  vs  {name_b}",
           f"verdict: {d['verdict']}",
           f"instructions: A={d['a']['count']} B={d['b']['count']} "
           f"(delta {d['b']['count'] - d['a']['count']:+d})",
           f"mnemonic-sequence similarity: {d['mnemonic_sequence_similarity']:.4f}"]
    if d["only_in_a"]:
        out.append(f"only in A: {', '.join(d['only_in_a'])}")
    if d["only_in_b"]:
        out.append(f"only in B: {', '.join(d['only_in_b'])}")
    if d["category_deltas"]:
        out.append("category deltas (A -> B):")
        for c, r in d["category_deltas"].items():
            out.append(f"  {c}: {r['a']} -> {r['b']} ({r['delta']:+d})")
    if d["mnemonic_deltas"]:
        out.append("mnemonic deltas (A -> B):")
        for r in d["mnemonic_deltas"]:
            out.append(f"  {r['mnemonic']}: {r['a']} -> {r['b']} ({r['delta']:+d})")
    if d["verdict"] == "SAME-MNEMONICS" and d["instruction_deltas"]:
        out.append("operand-level deltas (first 20):")
        for r in d["instruction_deltas"][:20]:
            out.append(f"  {r['instruction']}: {r['a']} -> {r['b']} ({r['delta']:+d})")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Diff the ISA of two AMDGPU code objects / objdump dumps.")
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--objdump", default=None, help="path to llvm-objdump for binary inputs")
    ap.add_argument("--fail-on-diff", action="store_true",
                    help="exit 1 unless the instruction streams are identical")
    args = ap.parse_args(argv)
    try:
        d = diff_files(args.a, args.b, objdump=args.objdump)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(d, indent=1, sort_keys=True) if args.json else render_text(d, args.a, args.b))
    if args.fail_on_diff and d["verdict"] != "IDENTICAL":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
