import subprocess, hashlib, struct
f = "/opt/rocm-7.2.4/lib/hipblaslt/library/TensileLibrary_HH_HH_HA_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.co"
raw = open(f, "rb").read()
payload = raw[32:]
p = subprocess.run(["/usr/bin/zstd", "-d", "-c"], input=payload, capture_output=True)
print("ZSTD_RC", p.returncode, "err", p.stderr[:200], flush=True)
out = p.stdout
print("OUT_LEN", len(out), "expect", struct.unpack_from("<Q", raw, 16)[0], flush=True)
print("OUT_HEAD_HEX", out[:120].hex(), flush=True)
print("OUT_HEAD_ASCII", out[:24], flush=True)
stored = struct.unpack_from("<Q", raw, 24)[0]
md = hashlib.md5(out).digest()
print("STORED", hex(stored), flush=True)
print("MD5_LE_FIRST8", hex(struct.unpack("<Q", md[:8])[0]), flush=True)
print("MD5_BE_FIRST8", hex(struct.unpack(">Q", md[:8])[0]), flush=True)
if out[:24] == b"__CLANG_OFFLOAD_BUNDLE__":
    n = struct.unpack_from("<Q", out, 24)[0]
    print("NUM_ENTRIES", n, flush=True)
    off = 32
    for i in range(min(n, 4)):
        a, b, c = struct.unpack_from("<QQQ", out, off)
        print(f"ENTRY{i} raw_u64s", a, b, c, flush=True)
        # interpretation A: offset,size,idlen
        idlen = c
        idbytes = out[off+24:off+24+idlen]
        print("  ID_AS_C", idbytes[:80], flush=True)
        # entry payload at offset a, size b: check ELF magic
        print("  PAYLOAD_AT_A", out[a:a+4].hex() if a < len(out) else "OOB", flush=True)
        off += 24 + idlen
print("DONE_CCOB_PROBE2", flush=True)
