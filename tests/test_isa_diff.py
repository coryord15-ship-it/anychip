"""Local, GPU-free tests for isa_diff.py (item 9).

Run: python3 tests/test_isa_diff.py   (exit 0 = all pass)
Covers: objdump text parsing (byte column + no-byte-column forms,
labels, comment stripping), categorization, identical / same-mnemonics
(operand-only) / different verdicts, histogram + category deltas,
only-in-A/B sets, sequence similarity, CLI --json and --fail-on-diff
exit codes, and the error paths (missing file, empty/unparseable
input, binary input with no usable objdump) -- a failed parse must be
an error, never a silent 'identical'.

The two synthetic dumps stand in for two winner kernels until the real
winner .co files are fetched from the box (file fetch only, no GPU);
box validation is NOT claimed here.
"""
import json, os, subprocess, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import isa_diff as idf

fails = []
def expect(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)

DUMP_A = """\
winner_a.co: file format elf64-amdgcn

Disassembly of section .text:

0000000000000000 <kernel_a>:
       0: 00 00 84 b8   s_mov_b32 s0, 0           ; comment here
       4: 01 00 80 bf   s_waitcnt vmcnt(0)
       8: 00 00 90 d1   v_mfma_f32_32x32x8f16 v[0:7], v8, v9, v[0:7]
       c: 00 00 90 d1   v_mfma_f32_32x32x8f16 v[0:7], v8, v9, v[0:7]
      10: 00 00 00 e0   buffer_load_dword v10, v11, s[0:3], 0 offen
      14: 00 00 82 bf   s_endpgm
"""

DUMP_B = """\
winner_b.co: file format elf64-amdgcn

Disassembly of section .text:

0000000000000000 <kernel_b>:
       0: s_mov_b32 s0, 0
       4: s_waitcnt vmcnt(0)
       8: v_mfma_f32_32x32x8f16 v[0:7], v8, v9, v[0:7]
       c: v_add_f32 v12, v13, v14
      10: ds_read_b32 v15, v16
      14: s_endpgm
"""


# ROCm llvm-objdump style: tab-indented bare mnemonic lines, address in
# a trailing // comment (real gfx1201 Tensile kernel output, box Dec 11)
DUMP_ROCM = """\
entry.bin:\tfile format elf64-amdgpu

Disassembly of section .text:

0000000000020400 <label_ASM_Start>:
\ts_load_b32 s20, s[0:1], 0x0                                // 000000020400: F4000500 F8000000
\ts_wait_kmcnt 0x0                                           // 000000020420: BFC70000
\tv_mfma_f32_32x32x8f16 v[0:7], v8, v9, v[0:7]
\ts_endpgm
"""


def test_isa_diff_end_to_end():
    # parsing
    sa = idf.parse_objdump_text(DUMP_A)
    sb = idf.parse_objdump_text(DUMP_B)
    expect(sa["count"] == 6, f"dump A parses 6 instructions (got {sa['count']})")
    expect(sb["count"] == 6, f"dump B (no byte column) parses 6 instructions (got {sb['count']})")
    expect(sa["labels"] == ["kernel_a"] and sb["labels"] == ["kernel_b"], "labels captured per dump")
    expect(sa["instructions"][0] == "s_mov_b32 s0, 0", "comment text stripped from operands")
    expect(sa["mnemonics"].count("v_mfma_f32_32x32x8f16") == 2, "repeated mnemonic counted twice")

    sr = idf.parse_objdump_text(DUMP_ROCM)
    expect(sr["count"] == 4, f"ROCm-style dump parses 4 instructions (got {sr['count']})")
    expect(sr["mnemonics"][0] == "s_load_b32" and sr["instructions"][0] == "s_load_b32 s20, s[0:1], 0x0",
           "ROCm-style operands kept, // encoding comment stripped")
    expect(sr["labels"] == ["label_ASM_Start"], "ROCm-style label captured")

    # categorization
    expect(idf.categorize("v_mfma_f32_32x32x8f16") == "matrix", "v_mfma_* -> matrix")
    expect(idf.categorize("v_swmmac_f32_16x16x32_f16") == "matrix", "v_swmmac_* -> matrix (2:4 sparse WMMA)")
    expect(idf.categorize("v_wmma_i32_16x16x32_iu4") == "matrix", "v_wmma_* iu4 -> matrix")
    _fam = idf.isa_families(["v_wmma_i32_16x16x32_iu4", "v_swmmac_f32_16x16x32_f16",
                             "v_swmmac_i32_16x16x32_iu8", "v_add_f32"])
    expect(_fam == {"v_wmma": 1, "v_swmmac": 2}, "isa_families counts wmma/swmmac separately")
    expect(idf.categorize("buffer_load_dword") == "vmem", "buffer_* -> vmem")
    expect(idf.categorize("ds_read_b32") == "lds", "ds_* -> lds")
    expect(idf.categorize("s_load_dword") == "smem", "s_load_* -> smem (before generic s_)")
    expect(idf.categorize("s_mov_b32") == "salu", "s_mov_* -> salu")
    expect(idf.categorize("v_add_f32") == "valu", "v_add_* -> valu")
    expect(idf.categorize("s_endpgm") == "branch", "s_endpgm -> branch")

    # identical
    d = idf.diff_streams(sa, idf.parse_objdump_text(DUMP_A))
    expect(d["verdict"] == "IDENTICAL", "same dump vs itself -> IDENTICAL")
    expect(d["mnemonic_sequence_similarity"] == 1.0, "identical -> similarity 1.0")
    expect(d["mnemonic_deltas"] == [] and d["category_deltas"] == {}, "identical -> no deltas")

    # operand-only difference: same mnemonic stream, one operand changed
    dump_a2 = DUMP_A.replace("s_mov_b32 s0, 0", "s_mov_b32 s0, 4")
    d = idf.diff_streams(sa, idf.parse_objdump_text(dump_a2))
    expect(d["verdict"] == "SAME-MNEMONICS", "operand-only change -> SAME-MNEMONICS")
    expect(d["mnemonic_deltas"] == [], "operand-only change -> no mnemonic deltas")
    expect(len(d["instruction_deltas"]) == 2, "operand-only change -> 2 instruction deltas (old + new)")

    # real difference
    d = idf.diff_streams(sa, sb)
    expect(d["verdict"] == "DIFFERENT", "A vs B -> DIFFERENT")
    expect(d["only_in_a"] == [] and d["only_in_b"] == ["ds_read_b32", "v_add_f32"] or
           set(d["only_in_b"]) == {"ds_read_b32", "v_add_f32"}, "only-in-B = ds_read_b32, v_add_f32")
    expect("buffer_load_dword" in d["only_in_a"], "only-in-A includes buffer_load_dword")
    mfma = [r for r in d["mnemonic_deltas"] if r["mnemonic"].startswith("v_mfma")]
    expect(mfma and mfma[0]["a"] == 2 and mfma[0]["b"] == 1 and mfma[0]["delta"] == -1,
           "mfma delta 2 -> 1 (-1)")
    expect(d["category_deltas"].get("matrix", {}).get("delta") == -1, "matrix category delta -1")
    expect(d["category_deltas"].get("lds", {}).get("delta") == 1, "lds category delta +1")
    expect(0.0 < d["mnemonic_sequence_similarity"] < 1.0, "partial similarity strictly between 0 and 1")

    # large-stream similarity fallback (real Tensile entries are ~10^5+ instrs;
    # SequenceMatcher did not finish in a 900 s box window, Dec 11, 2026)
    big_a = {"count": 60000, "mnemonics": ["s_mov_b32"] * 60000,
             "instructions": ["s_mov_b32 s0, 0"] * 60000, "labels": []}
    big_b = {"count": 60000, "mnemonics": ["s_mov_b32"] * 30000 + ["v_add_f32"] * 30000,
             "instructions": ["s_mov_b32 s0, 0"] * 30000 + ["v_add_f32 v1, v2, v3"] * 30000, "labels": []}
    d = idf.diff_streams(big_a, big_b)
    expect(d["similarity_method"] == "multiset-dice-large-stream", "large streams use the labelled multiset fallback")
    expect(abs(d["mnemonic_sequence_similarity"] - 0.5) < 1e-9, "multiset Dice for half-overlap streams = 0.5")
    d = idf.diff_streams(big_a, big_a)
    expect(d["mnemonic_sequence_similarity"] == 1.0 and d["verdict"] == "IDENTICAL",
           "large identical streams -> similarity 1.0, IDENTICAL")
    d = idf.diff_streams(sa, sb)
    expect(d["similarity_method"] == "sequence", "small streams keep the exact sequence ratio")

    # CLI + error paths, on real files
    TOOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "isa_diff.py")
    with tempfile.TemporaryDirectory() as td:
        pa, pb = os.path.join(td, "a.txt"), os.path.join(td, "b.txt")
        open(pa, "w").write(DUMP_A)
        open(pb, "w").write(DUMP_B)
        r = subprocess.run([sys.executable, TOOL, pa, pb, "--json"], capture_output=True, text=True)
        expect(r.returncode == 0 and json.loads(r.stdout)["verdict"] == "DIFFERENT",
               "CLI --json computes DIFFERENT, exit 0")
        r = subprocess.run([sys.executable, TOOL, pa, pa, "--fail-on-diff"], capture_output=True, text=True)
        expect(r.returncode == 0, "CLI --fail-on-diff on identical input exits 0")
        r = subprocess.run([sys.executable, TOOL, pa, pb, "--fail-on-diff"], capture_output=True, text=True)
        expect(r.returncode == 1, "CLI --fail-on-diff on different input exits 1")
        r = subprocess.run([sys.executable, TOOL, pa, os.path.join(td, "nope")], capture_output=True, text=True)
        expect(r.returncode == 2, "missing file -> exit 2, not a fake diff")
        empty = os.path.join(td, "empty.txt")
        open(empty, "w").write("not a dump at all\n")
        r = subprocess.run([sys.executable, TOOL, pa, empty], capture_output=True, text=True)
        expect(r.returncode == 2, "unparseable input -> exit 2, never reported identical")
        # CCOB bundle (real ROCm 7.x Tensile .co format, found on the box
        # Dec 11, 2026): must be named precisely, exit 2, never a fake diff
        ccob = os.path.join(td, "winner.co")
        open(ccob, "wb").write(b"CCOB\x03\x00\x01\x00" + bytes(range(256)) * 4)
        expect(idf.detect_bundle_format(open(ccob, "rb").read()) is not None
               and "CCOB" in idf.detect_bundle_format(open(ccob, "rb").read()),
               "CCOB magic detected as a bundle format")
        expect(idf.detect_bundle_format(b"\x7fELF" + b"\x00" * 64) is None,
               "plain ELF is not misdetected as a bundle")
        try:
            idf.load_stream(ccob)
            expect(False, "CCOB input must raise, not parse")
        except ValueError as e:
            expect("CCOB" in str(e) and "extraction" in str(e),
                   "CCOB load error names the format and the extraction requirement")
        r = subprocess.run([sys.executable, TOOL, pa, ccob], capture_output=True, text=True)
        expect(r.returncode == 2 and "CCOB" in r.stderr, "CLI on CCOB input -> exit 2 naming CCOB")

    # real llvm-objdump path, when the tool exists on this machine: compile
    # nothing -- disassemble any small system object if one is handy; the
    # check is that a binary input goes through objdump, not that a specific
    # file exists. Skipped (not failed) when no candidate is present.
    tool = idf.find_objdump()
    cand = None
    for pat in ("/usr/lib/x86_64-linux-gnu/libc_nonshared.a",):
        if os.path.isfile(pat):
            cand = pat
            break
    if tool and cand:
        try:
            s = idf.load_stream(cand)
            expect(s["count"] > 0, "binary archive disassembled via llvm-objdump, instructions parsed")
        except ValueError as e:
            expect(False, f"binary load via objdump should succeed: {e}")
    else:
        print("SKIP binary-objdump check (no llvm-objdump or no candidate object on this machine)")

    print()
    if fails:
        print(f"{len(fails)} FAILURES")
    assert not fails, f"{len(fails)} check(s) failed: {fails}"
    print("ALL PASS")


if __name__ == "__main__":
    try:
        test_isa_diff_end_to_end()
    except AssertionError:
        sys.exit(1)
    sys.exit(0)
