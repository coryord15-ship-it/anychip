#!/usr/bin/env python3
"""ccob_extract.py - extract a CCOB (Compressed Clang Offload Bundle).

ROCm 7.x hipBLASLt TensileLibrary .co files are not ELF: they are CCOB
bundles (LLVM's CompressedOffloadBundle format, clang/lib/Driver/
OffloadBundler.cpp + llvm/lib/Object/OffloadBundle.cpp). Stock and ROCm
llvm-objdump reject them, so an ISA diff needs this extraction step
first (item 9 remainder, found on the box Dec 11, 2026).

Format (little-endian throughout, verified against LLVM source and
against the real ROCm 7.2.4 gfx1201 files on the box, Dec 11, 2026):
  - Magic "CCOB" (4 bytes)
  - Version (u16): 1, 2 or 3
  - Compression method (u16): llvm::compression::Format -- 0 = zlib,
    1 = zstd
  - Total file size (u32 in v2, u64 in v3; absent in v1)
  - Uncompressed size (u32 in v1/v2, u64 in v3)
  - Truncated MD5 hash (u64): low 64 bits of the MD5 of the
    uncompressed data, i.e. int.from_bytes(md5.digest()[:8], "little")
    (verified byte-exact on the box)
  - Compressed payload (zlib or zstd stream)
Header sizes: v1 = 20, v2 = 24, v3 = 32 bytes.

The decompressed payload is a clang offload bundle:
  - Magic "__CLANG_OFFLOAD_BUNDLE__" (24 bytes)
  - Entry count (u64)
  - Per entry: offset (u64, from bundle start), size (u64),
    ID length (u64), ID bytes; payload at [offset, offset+size).
    Zero-size entries (e.g. an empty host entry) carry no payload.

Decompression: zlib is stdlib. Zstd uses the `zstandard` module when
importable, else the `zstd`/`unzstd` CLI when present (the box has
/usr/bin/zstd); with neither, extraction fails with a precise error --
never a silent empty result. Like LLVM's own decompress(), a hash
mismatch is reported (hash_match=False), not hidden; the uncompressed
size, by contrast, is enforced strictly.

Stdlib only. Usage:
  ccob_extract.py <file.co> [--out-dir DIR] [--json]
With --out-dir, each non-empty entry payload is written to
<stem>.<index>.<sanitized-id>.bin and the paths are reported.
Exit codes: 0 extracted, 2 bad input / extraction failed.
"""
import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import zlib

MAGIC = b"CCOB"
BUNDLE_MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"
HEADER_SIZES = {1: 20, 2: 24, 3: 32}
METHODS = {0: "zlib", 1: "zstd"}


def parse_header(raw):
    """Parse + validate a CCOB header. Returns a dict; raises ValueError."""
    if len(raw) < 4 or raw[:4] != MAGIC:
        raise ValueError("not a CCOB bundle (missing 'CCOB' magic)")
    if len(raw) < HEADER_SIZES[1]:
        raise ValueError(f"truncated CCOB file: {len(raw)} bytes, smaller than a v1 header")
    version, method = struct.unpack_from("<HH", raw, 4)
    if version not in HEADER_SIZES:
        raise ValueError(f"unsupported CCOB version {version} (known: 1, 2, 3)")
    if len(raw) < HEADER_SIZES[version]:
        raise ValueError(f"truncated CCOB v{version} header: {len(raw)} bytes")
    if method not in METHODS:
        raise ValueError(f"unknown CCOB compression method {method} (known: 0=zlib, 1=zstd)")
    off = 8
    total_size = None
    if version == 2:
        total_size = struct.unpack_from("<I", raw, off)[0]; off += 4
    elif version == 3:
        total_size = struct.unpack_from("<Q", raw, off)[0]; off += 8
    if version == 3:
        uncompressed_size = struct.unpack_from("<Q", raw, off)[0]; off += 8
    else:
        uncompressed_size = struct.unpack_from("<I", raw, off)[0]; off += 4
    stored_hash = struct.unpack_from("<Q", raw, off)[0]; off += 8
    assert off == HEADER_SIZES[version]
    if total_size is not None and total_size != len(raw):
        raise ValueError(
            f"CCOB v{version} total-size field ({total_size}) != file size ({len(raw)})")
    return {"version": version, "method": METHODS[method], "method_code": method,
            "total_size": total_size, "uncompressed_size": uncompressed_size,
            "stored_hash": stored_hash, "header_size": HEADER_SIZES[version]}


def _decompress_zstd(payload, uncompressed_size):
    try:
        import zstandard  # type: ignore
        dctx = zstandard.ZstdDecompressor()
        return dctx.decompress(payload, max_output_size=uncompressed_size)
    except ImportError:
        pass
    import shutil
    exe = shutil.which("zstd") or shutil.which("unzstd")
    if not exe:
        raise ValueError(
            "CCOB payload is zstd-compressed but no zstd decoder is available "
            "(python module 'zstandard' not installed and no zstd/unzstd CLI on PATH)")
    proc = subprocess.run([exe, "-d", "-c"], input=payload, capture_output=True, timeout=600)
    if proc.returncode != 0:
        raise ValueError(f"zstd CLI failed to decompress CCOB payload: "
                         f"{proc.stderr.decode(errors='replace').strip()[:300]}")
    return proc.stdout


def decompress_ccob(raw):
    """Decompress a whole CCOB file. Returns (header_dict, uncompressed_bytes).

    The uncompressed size is enforced; the truncated-MD5 check is
    reported as header['hash_match'] (True/False), mirroring LLVM,
    which reports a mismatch instead of failing on it.
    """
    header = parse_header(raw)
    payload = raw[header["header_size"]:]
    if header["method"] == "zlib":
        try:
            dobj = zlib.decompressobj()
            out = dobj.decompress(payload)
            out += dobj.flush()
        except zlib.error as e:
            raise ValueError(f"zlib decompression of CCOB payload failed: {e}")
        if not dobj.eof:
            raise ValueError("zlib stream in CCOB payload is truncated (never reached end-of-stream)")
    else:
        out = _decompress_zstd(payload, header["uncompressed_size"])
    if len(out) != header["uncompressed_size"]:
        raise ValueError(
            f"CCOB uncompressed size mismatch: header says {header['uncompressed_size']}, "
            f"decompressed {len(out)}")
    digest = hashlib.md5(out).digest()
    header["hash_match"] = (int.from_bytes(digest[:8], "little") == header["stored_hash"])
    return header, out


def parse_offload_bundle(data):
    """Parse the decompressed clang offload bundle -> list of entries.

    Each entry: {id, offset, size, data}. Raises ValueError on any
    structural inconsistency -- a malformed bundle is an error, never
    a partial/guessed entry list.
    """
    if len(data) < 32 or data[:24] != BUNDLE_MAGIC:
        raise ValueError("decompressed CCOB payload is not a clang offload bundle "
                         "(missing '__CLANG_OFFLOAD_BUNDLE__' magic)")
    count = struct.unpack_from("<Q", data, 24)[0]
    entries, off = [], 32
    for i in range(count):
        if off + 24 > len(data):
            raise ValueError(f"offload bundle entry {i} header overruns the bundle")
        eoff, esize, idlen = struct.unpack_from("<QQQ", data, off)
        off += 24
        if off + idlen > len(data):
            raise ValueError(f"offload bundle entry {i} ID overruns the bundle")
        eid = data[off:off + idlen].decode("utf-8", errors="replace")
        off += idlen
        if eoff + esize > len(data):
            raise ValueError(
                f"offload bundle entry {i} ({eid!r}) payload [{eoff}, {eoff + esize}) "
                f"overruns the bundle ({len(data)} bytes)")
        entries.append({"id": eid, "offset": eoff, "size": esize,
                        "data": data[eoff:eoff + esize]})
    return entries


def extract(raw):
    """Full pipeline: CCOB bytes -> (header, entries)."""
    header, data = decompress_ccob(raw)
    return header, parse_offload_bundle(data)


def extract_file(path):
    if not os.path.isfile(path):
        raise ValueError(f"no such file: {path}")
    with open(path, "rb") as fh:
        return extract(fh.read())


def _safe_id(eid):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", eid).strip("_") or "entry"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Extract a CCOB (Compressed Clang Offload Bundle).")
    ap.add_argument("file")
    ap.add_argument("--out-dir", default=None,
                    help="write each non-empty entry payload to this directory")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    try:
        header, entries = extract_file(args.file)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    written = []
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(args.file))[0]
        for i, e in enumerate(entries):
            if e["size"] == 0:
                continue
            p = os.path.join(args.out_dir, f"{stem}.{i}.{_safe_id(e['id'])}.bin")
            with open(p, "wb") as fh:
                fh.write(e["data"])
            written.append(p)
    report = {"file": args.file,
              "header": {k: (hex(v) if k == "stored_hash" else v) for k, v in header.items()},
              "entries": [{"id": e["id"], "offset": e["offset"], "size": e["size"]}
                          for e in entries],
              "written": written}
    if args.json:
        print(json.dumps(report, indent=1, sort_keys=True))
    else:
        print(f"CCOB v{header['version']} {header['method']} "
              f"uncompressed={header['uncompressed_size']} hash_match={header['hash_match']}")
        for e in report["entries"]:
            print(f"  entry {e['id']!r}: offset={e['offset']} size={e['size']}")
        for p in written:
            print(f"  wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
