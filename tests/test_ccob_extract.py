"""Local, GPU-free tests for ccob_extract.py + isa_diff CCOB support.

Run: python3 tests/test_ccob_extract.py   (exit 0 = all pass)
Covers: CCOB header parsing for v1/v2/v3 (layout verified against
LLVM's CompressedOffloadBundle source and, for v3/zstd, against the
real ROCm 7.2.4 gfx1201 Tensile .co files on the box Dec 11, 2026),
zlib round-trips through a synthetic clang offload bundle, strict
size enforcement, truncated-MD5 reporting, corrupt-input refusals
(bad magic, unknown version/method, total-size mismatch, truncated
payload, malformed inner bundle, entry overrun), the zstd error path
when no decoder exists, and isa_diff diffing two CCOB files whose
entries carry objdump text dumps. Box validation of the real zstd
files is NOT claimed here -- it is recorded separately in
build-state.md when run.
"""
import hashlib, json, os, struct, subprocess, sys, tempfile, zlib
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import ccob_extract as ccob
import isa_diff as idf

fails = []
def expect(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)

def build_bundle(entries):
    """entries: list of (id, payload bytes). Returns offload-bundle bytes."""
    header_size = 32 + sum(24 + len(eid.encode()) for eid, _ in entries)
    # payloads are 4096-aligned in real bundles; alignment is not required
    # by the parser, so pack them tightly here.
    off = header_size
    out = [b"__CLANG_OFFLOAD_BUNDLE__", struct.pack("<Q", len(entries))]
    payloads = []
    for eid, payload in entries:
        out.append(struct.pack("<QQQ", off, len(payload), len(eid.encode())))
        out.append(eid.encode())
        payloads.append(payload)
        off += len(payload)
    return b"".join(out + payloads)

def build_ccob(bundle_bytes, version=2, method=0):
    if method == 0:
        comp = zlib.compress(bundle_bytes)
    else:
        raise ValueError("test builder only does zlib")
    h = int.from_bytes(hashlib.md5(bundle_bytes).digest()[:8], "little")
    if version == 1:
        header = b"CCOB" + struct.pack("<HHIQ", 1, method, len(bundle_bytes), h)
    elif version == 2:
        total = 24 + len(comp)
        header = b"CCOB" + struct.pack("<HHIIQ", 2, method, total, len(bundle_bytes), h)
    else:
        total = 32 + len(comp)
        header = b"CCOB" + struct.pack("<HHQQQ", 3, method, total, len(bundle_bytes), h)
    return header + comp

PAYLOAD_A = b"payload-a-bytes"
PAYLOAD_B = b"\x7fELF-fake-device-code"
BUNDLE = build_bundle([("host-x86_64-unknown-linux-gnu-", b""),
                       ("hipv4-amdgcn-amd-amdhsa--gfx1201", PAYLOAD_B),
                       ("other-target", PAYLOAD_A)])


def must_raise(fn, msg, needle=None):
    try:
        fn()
        expect(False, msg)
    except ValueError as e:
        expect(needle is None or needle in str(e), msg + (f" (error: {e})" if needle is None else ""))


def zstd_available():
    try:
        import zstandard  # noqa
        return True
    except ImportError:
        import shutil
        return bool(shutil.which("zstd") or shutil.which("unzstd"))


DUMP_A = """\
x.co: file format elf64-amdgcn

Disassembly of section .text:

0000000000000000 <kernel_a>:
       0: 00 00 84 b8   s_mov_b32 s0, 0
       4: 00 00 90 d1   v_mfma_f32_32x32x8f16 v[0:7], v8, v9, v[0:7]
       8: 00 00 82 bf   s_endpgm
"""
DUMP_B = DUMP_A.replace("v_mfma_f32_32x32x8f16 v[0:7], v8, v9, v[0:7]",
                        "v_add_f32 v12, v13, v14")


def test_ccob_extract_end_to_end():
    # header parsing + round-trip, all three versions (zlib)
    for v in (1, 2, 3):
        raw = build_ccob(BUNDLE, version=v)
        hdr = ccob.parse_header(raw)
        expect(hdr["version"] == v and hdr["method"] == "zlib" and hdr["header_size"] == ccob.HEADER_SIZES[v],
               f"v{v} header parses (version/method/header size)")
        expect(hdr["uncompressed_size"] == len(BUNDLE), f"v{v} uncompressed size field")
        if v >= 2:
            expect(hdr["total_size"] == len(raw), f"v{v} total size == file size")
        hdr2, entries = ccob.extract(raw)
        expect(hdr2["hash_match"] is True, f"v{v} truncated-MD5 hash matches")
        expect([e["id"] for e in entries] == ["host-x86_64-unknown-linux-gnu-",
                                              "hipv4-amdgcn-amd-amdhsa--gfx1201", "other-target"],
               f"v{v} entry IDs round-trip")
        expect(entries[0]["size"] == 0 and entries[1]["data"] == PAYLOAD_B and entries[2]["data"] == PAYLOAD_A,
               f"v{v} entry payloads round-trip byte-exact (incl. zero-size host entry)")

    # hash mismatch is reported, not hidden and not a hard failure (LLVM parity)
    raw = bytearray(build_ccob(BUNDLE, version=2))
    raw[16] ^= 0xFF  # stored hash field (v2: hash at offset 16)
    hdr, _entries = ccob.extract(bytes(raw))
    expect(hdr["hash_match"] is False, "corrupted stored hash -> hash_match=False, extraction still succeeds")

    # corrupt inputs must raise, never guess
    must_raise(lambda: ccob.parse_header(b"NOPE" + b"\x00" * 32), "bad magic refused", "CCOB")
    must_raise(lambda: ccob.parse_header(b"CCOB" + struct.pack("<HH", 9, 0) + b"\x00" * 24),
               "unknown version refused", "version 9")
    bad_method = b"CCOB" + struct.pack("<HHIQ", 1, 7, 0, 0)
    must_raise(lambda: ccob.parse_header(bad_method), "unknown method refused", "method 7")
    raw = bytearray(build_ccob(BUNDLE, version=2)); raw[8:12] = struct.pack("<I", 999999)
    must_raise(lambda: ccob.parse_header(bytes(raw)), "v2 total-size mismatch refused", "total-size")
    raw = build_ccob(BUNDLE, version=2)
    must_raise(lambda: ccob.decompress_ccob(raw[:-4]), "truncated zlib payload refused")
    # uncompressed-size lie: rebuild v1 with a wrong size field
    comp = zlib.compress(BUNDLE)
    h = int.from_bytes(hashlib.md5(BUNDLE).digest()[:8], "little")
    lie = b"CCOB" + struct.pack("<HHIQ", 1, 0, len(BUNDLE) + 5, h) + comp
    must_raise(lambda: ccob.decompress_ccob(lie), "uncompressed-size mismatch refused", "size mismatch")
    must_raise(lambda: ccob.extract(build_ccob(b"not a bundle at all", version=2)),
               "non-bundle payload refused", "offload bundle")
    # entry payload overrun
    bad_bundle = (b"__CLANG_OFFLOAD_BUNDLE__" + struct.pack("<Q", 1)
                  + struct.pack("<QQQ", 56, 10**6, 3) + b"abc")
    must_raise(lambda: ccob.extract(build_ccob(bad_bundle, version=2)),
               "entry payload overrun refused", "overruns")

    # zstd: round-trip if a decoder exists locally, else the precise error
    _zpayload = b"\x28\xb5\x2f\xfd" + b"\x00" * 8
    raw_z = b"CCOB" + struct.pack("<HHQQQ", 3, 1, 32 + len(_zpayload), len(BUNDLE), h) + _zpayload
    try:
        ccob.decompress_ccob(raw_z)
        expect(zstd_available(), "zstd payload decompressed only when a decoder exists")
    except ValueError as e:
        # The payload above is malformed (magic + zero padding), so a
        # decoder being present does NOT make it decodable: with a decoder
        # the tool must still refuse it, with a precise error naming zstd
        # ("zstd CLI failed ..." / module error). With no decoder the
        # refusal must be the no-decoder error. Either way the contract is
        # a precise error naming zstd -- availability only decides WHICH
        # precise error. (CI runners ship /usr/bin/zstd, the dev box does
        # not; the old check assumed the no-decoder branch whenever a
        # ValueError surfaced and failed wherever a decoder exists.)
        expect("zstd" in str(e),
               "zstd payload refused -> precise error naming zstd")
        expect(zstd_available() or "no zstd decoder is available" in str(e),
               "zstd payload with no decoder -> precise error naming zstd")

    # CLI
    TOOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ccob_extract.py")
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "winner.co")
        open(p, "wb").write(build_ccob(BUNDLE, version=3))
        r = subprocess.run([sys.executable, TOOL, p, "--json"], capture_output=True, text=True)
        rep = json.loads(r.stdout) if r.returncode == 0 else {}
        expect(r.returncode == 0 and rep.get("header", {}).get("hash_match") is True
               and len(rep.get("entries", [])) == 3, "CLI --json extracts v3 bundle, 3 entries")
        outdir = os.path.join(td, "out")
        r = subprocess.run([sys.executable, TOOL, p, "--out-dir", outdir], capture_output=True, text=True)
        files = sorted(os.listdir(outdir)) if os.path.isdir(outdir) else []
        expect(r.returncode == 0 and len(files) == 2, "CLI --out-dir writes only the 2 non-empty entries")
        bad = os.path.join(td, "bad.co")
        open(bad, "wb").write(b"CCOB\x03\x00\x01\x00" + bytes(range(256)) * 4)
        r = subprocess.run([sys.executable, TOOL, bad], capture_output=True, text=True)
        expect(r.returncode == 2 and "CCOB" in r.stderr, "CLI on garbage CCOB -> exit 2 naming CCOB")

    # isa_diff integration: CCOB entries carrying objdump text dumps
    with tempfile.TemporaryDirectory() as td:
        pa, pb = os.path.join(td, "a.co"), os.path.join(td, "b.co")
        open(pa, "wb").write(build_ccob(build_bundle(
            [("hipv4-amdgcn-amd-amdhsa--gfx1201", DUMP_A.encode())]), version=2))
        open(pb, "wb").write(build_ccob(build_bundle(
            [("hipv4-amdgcn-amd-amdhsa--gfx1201", DUMP_B.encode())]), version=2))
        d = idf.diff_files(pa, pb)
        expect(d["verdict"] == "DIFFERENT", "isa_diff diffs two CCOB files end to end -> DIFFERENT")
        expect(d["a"]["count"] == 3 and d["b"]["count"] == 3, "CCOB entry instructions counted (3 each)")
        d = idf.diff_files(pa, pa)
        expect(d["verdict"] == "IDENTICAL", "CCOB vs itself -> IDENTICAL")
        # the pre-extraction garbage CCOB still errors precisely (existing contract)
        garbage = os.path.join(td, "g.co")
        open(garbage, "wb").write(b"CCOB\x03\x00\x01\x00" + bytes(range(256)) * 4)
        try:
            idf.load_stream(garbage)
            expect(False, "garbage CCOB must raise, not parse")
        except ValueError as e:
            expect("CCOB" in str(e) and "extraction" in str(e),
                   "garbage CCOB error still names CCOB + extraction")

    print()
    if fails:
        print(f"{len(fails)} FAILURES")
    assert not fails, f"{len(fails)} check(s) failed: {fails}"
    print("ALL PASS")


if __name__ == "__main__":
    try:
        test_ccob_extract_end_to_end()
    except AssertionError:
        sys.exit(1)
    sys.exit(0)
