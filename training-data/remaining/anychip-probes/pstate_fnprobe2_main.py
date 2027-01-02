# ==== AnyChip power_state_hold: PMLog layout discovery.
# PMLog answers (rc=0) but its sensor indices are unknown. Identify
# them by measurement: dump the raw int stream for the 5700 XT at
# idle, then during a 15 s GEMV burn. The anchors are known physics:
# under load the 5700 XT memory clock MUST read 1750 (GDDR6 14 Gbps),
# gfx clock ~1800-1980, activity ~100. Whichever indices land on the
# anchors ARE the sensors. Also dumps the OverdriveN X2 clock calls.
import base64
import ctypes
import json
import struct
import time

import numpy as np


def result_line(kind, rec):
    print("RESULT " + json.dumps({"kind": kind, **rec},
                                 separators=(",", ":")), flush=True)


def pmlog_raw(dll, ctx, index, n_ints=520):
    buf = ctypes.create_string_buffer(n_ints * 4)
    rc = dll.ADL2_New_QueryPMLogData_Get(
        ctx, index, ctypes.cast(buf, ctypes.c_void_p))
    if rc != 0:
        return {"rc": rc}
    ints = [int.from_bytes(buf.raw[i:i + 4], "little", signed=True)
            for i in range(0, n_ints * 4, 4)]
    return {"rc": rc, "ints": ints}


def x2_dump(dll, name, ctx, index):
    fn = getattr(dll, name)
    buf = ctypes.create_string_buffer(256)
    try:
        rc = fn(ctx, index, ctypes.cast(buf, ctypes.c_void_p))
    except Exception as exc:
        return {"rc": f"exc {type(exc).__name__}"}
    ints = [int.from_bytes(buf.raw[i:i + 4], "little", signed=True)
            for i in range(0, 64, 4)]
    return {"rc": rc, "ints": ints}


def main():
    dll = ctypes.WinDLL("atiadlxx.dll")
    reader = ADLReader(enum_connected=1)
    by_name = {ad["name"]: ad for ad in reader.adapters()}
    ad5700 = next(a for a in reader.adapters() if "5700" in a["name"])
    idx = ad5700["index"]

    result_line("pmlog_idle_5700", pmlog_raw(dll, reader.ctx, idx))
    result_line("x2_idle", {
        "sys": x2_dump(dll, "ADL2_OverdriveN_SystemClocksX2_Get",
                       reader.ctx, idx),
        "mem": x2_dump(dll, "ADL2_OverdriveN_MemoryClocksX2_Get",
                       reader.ctx, idx)})

    # 15 s GEMV burn on the 5700 (fp32, fmt 5), PMLog dumps mid/post.
    cx = Compute("5700")
    pipe, _ = cx.make_pipeline(base64.b64decode(GEMV_SPV_B64), 16)
    rows, k = 4096, 4096
    rng = np.random.default_rng(7)
    ba = cx.make_buffer(rows * k * 4)
    ba.write(rng.standard_normal(rows * k).astype(np.float32).tobytes())
    bb = cx.make_buffer(k * 4)
    bb.write(rng.standard_normal(k).astype(np.float32).tobytes())
    bo = cx.make_buffer(256 * 4)
    cx.bind(pipe, [ba, bb, bo])
    push = struct.pack("<IIII", 5, rows, k, 48)
    t0 = time.perf_counter()
    dumped = set()
    while time.perf_counter() - t0 < 15:
        cx.run(pipe, push, 256)
        el = time.perf_counter() - t0
        for mark in (7, 14):
            if el >= mark and mark not in dumped:
                dumped.add(mark)
                result_line(f"pmlog_burn{mark}_5700",
                            pmlog_raw(dll, reader.ctx, idx))
    result_line("x2_burn", {
        "sys": x2_dump(dll, "ADL2_OverdriveN_SystemClocksX2_Get",
                       reader.ctx, idx),
        "mem": x2_dump(dll, "ADL2_OverdriveN_MemoryClocksX2_Get",
                       reader.ctx, idx)})
    result_line("pmlog_idle_9070",
                pmlog_raw(dll, reader.ctx,
                          next(a for a in reader.adapters()
                               if "9070" in a["name"])["index"]))
    result_line("pmlog_idle_igpu",
                pmlog_raw(dll, reader.ctx,
                          next(a for a in reader.adapters()
                               if "Graphics" in a["name"])["index"]))
    print("=== ANYCHIP-PSTATE-FNPROBE2 DONE (status=done) ===", flush=True)


main()
