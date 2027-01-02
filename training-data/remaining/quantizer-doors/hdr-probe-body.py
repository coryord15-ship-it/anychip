CONFIG = __CFG__  # fill_submit placeholder (unused)
import json, struct, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

def read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")

def header(path):
    with open(path, "rb") as f:
        magic, ver, nt, nkv = struct.unpack("<I I Q Q", f.read(24))
        assert magic == 0x46554747, magic
        for _ in range(nkv):
            read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            if vt == 8: read_str(f)
            elif vt == 9:
                et = struct.unpack("<I", f.read(4))[0]; n = struct.unpack("<Q", f.read(8))[0]
                for _ in range(n):
                    if et == 8: read_str(f)
                    else: f.seek({0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}[et], 1)
            else:
                f.seek({0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}[vt], 1)
        tens = []
        for _ in range(nt):
            name = read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
            ty = struct.unpack("<I", f.read(4))[0]
            f.read(8)
            p = 1
            for d in dims: p *= d
            tens.append((name, dims, ty, p))
        return tens

EMBED = {"token_embd.weight", "per_layer_token_embd.weight"}
for tag, path in [("master-f16", r"D:\models\work\auth-phase2\qwen4-f16.gguf"),
                  ("q4km-p1", r"D:\models\llm\unsloth\Qwen4-35B-A3B-GGUF\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")]:
    tens = header(path)
    total = sum(t[3] for t in tens)
    elig = sum(t[3] for t in tens if t[2] == 1 and t[0] not in EMBED and len(t[1]) in (2, 3) and t[1][0] % 256 == 0 and t[1][1] >= 16)
    top = sorted(tens, key=lambda t: -t[3])[:8]
    print("RESULT " + json.dumps({"kind": "hdr", "tag": tag, "ntensors": len(tens),
        "total_params": total, "eligible_params": elig,
        "top": [{"n": n, "dims": list(d), "ty": ty, "params": p} for n, d, ty, p in top]}), flush=True)
print("=== HDR PROBE DONE (status=done) ===", flush=True)
