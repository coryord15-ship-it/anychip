import os, glob, hashlib, struct
files = [
 "/opt/rocm-7.2.4/lib/hipblaslt/library/TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.co",
 "/opt/rocm-7.2.4/lib/hipblaslt/library/TensileLibrary_HH_HH_HA_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.co",
]
for f in files:
    if not os.path.isfile(f):
        print("MISSING", f, flush=True); continue
    raw = open(f, "rb").read()
    print("FILE", os.path.basename(f), "size", len(raw), flush=True)
    print("HEX64", raw[:64].hex(), flush=True)
    print("U16", struct.unpack_from("<HHHH", raw, 0), flush=True)
    # try interpretations
    ver, method = struct.unpack_from("<HH", raw, 4)
    print("VER_METHOD", ver, method, flush=True)
    if ver == 1:
        usize, h = struct.unpack_from("<IQ", raw, 8)
        print("V1 usize hash", usize, hex(h), "hdr", 20, flush=True)
        payload = raw[20:]
    elif ver == 2:
        fsize, usize, h = struct.unpack_from("<IIQ", raw, 8) if False else (None,None,None)
        # order per LLVM decompress: version, method, totalfile, uncompressed, hash
        total, usize2 = struct.unpack_from("<II", raw, 8)
        h = struct.unpack_from("<Q", raw, 16)[0]
        print("V2 total usize hash", total, usize2, hex(h), "hdr", 24, flush=True)
        payload = raw[24:]
    elif ver == 3:
        total, usize2 = struct.unpack_from("<QQ", raw, 8)
        h = struct.unpack_from("<Q", raw, 24)[0]
        print("V3 total usize hash", total, usize2, hex(h), "hdr", 32, flush=True)
        payload = raw[32:]
    else:
        print("UNKNOWN_VER", flush=True); payload = b""
    print("PAYLOAD_HEAD", payload[:16].hex(), flush=True)
    # try zlib
    try:
        import zlib
        d = zlib.decompressobj()
        out = d.decompress(payload)
        print("ZLIB_OK", len(out), "unused", len(d.unused_data), "eof", d.eof, "head", out[:16].hex(), flush=True)
        print("MD5LOW", hex(struct.unpack("<Q", hashlib.md5(out).digest()[:8])[0]), flush=True)
    except Exception as e:
        print("ZLIB_FAIL", e, flush=True)
    try:
        import zstandard
        print("ZSTD_MOD present", flush=True)
    except Exception as e:
        print("ZSTD_MOD absent", e, flush=True)
print("TOOLS", flush=True)
import shutil, subprocess
for t in ["clang-offload-bundler", "roc-obj-extract"]:
    print(t, shutil.which(t), flush=True)
for p in ["/opt/rocm/llvm/bin/clang-offload-bundler", "/opt/rocm/bin/clang-offload-bundler", "/usr/bin/zstd", "/usr/bin/unzstd"]:
    print(p, os.path.exists(p), flush=True)
print("DONE_CCOB_PROBE", flush=True)
