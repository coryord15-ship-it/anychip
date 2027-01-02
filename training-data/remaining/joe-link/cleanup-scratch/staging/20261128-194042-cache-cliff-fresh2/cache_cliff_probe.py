#!/usr/bin/env python3
# cache_cliff_probe.py -- Infinity Cache / L2 cliff sweep for Cory's RX 9070 XT (gfx1201)
# One file owns it end to end: environment readout, bandwidth sweep, GEMM sweep,
# stride spot-check, results written beside this script. No network, no installs,
# no deletes, no autostart. Run:  python cache_cliff_probe.py
# If torch is missing it says so in big text and exits 1 -- nothing is harmed.

import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
TXT = os.path.join(os.getcwd(), "results", "cache_cliff_results.txt")
JSN = os.path.join(os.getcwd(), "results", "cache_cliff_results.json")
_lines = []


def say(msg=""):
    print(msg, flush=True)
    _lines.append(str(msg))


def flush_txt():
    with open(TXT, "w") as f:
        f.write("\n".join(_lines) + "\n")


def flush_json(obj):
    try:
        with open(JSN, "w") as f:
            json.dump(obj, f, indent=1)
    except Exception:
        pass


def banner(step, total, msg):
    say("")
    say("=" * 68)
    say("STEP %d of %d: %s" % (step, total, msg))
    say("=" * 68)


def main():
    say("CACHE CLIFF PROBE -- RX 9070 XT (gfx1201) -- Infinity Cache hunt")
    say("Started: " + time.strftime("%Y-%m-%d %H:%M:%S"))
    say("This takes about 2-4 minutes. Each slow step announces itself first.")

    try:
        import torch
    except Exception:
        say("")
        say("############################################################")
        say("##  TORCH NOT FOUND in this Python.")
        say("##  Nothing ran, nothing is broken.")
        say("##  Tell Joe: 'the probe python has no torch' and he will")
        say("##  aim the launcher at the Prospector worker's Python.")
        say("############################################################")
        flush_txt()
        flush_json({"status": "torch_missing",
                    "note": "torch not importable in this Python; nothing ran"})
        return 1

    if not torch.cuda.is_available():
        say("FAIL: torch is present but reports no GPU device.")
        flush_txt()
        flush_json({"status": "no_gpu", "torch": torch.__version__,
                    "note": "torch present but no GPU device reported"})
        return 1

    dev = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(0)
    arch = getattr(props, "gcnArchName", "?")
    results = {
        "torch": torch.__version__,
        "hip": getattr(torch.version, "hip", None),
        "device": torch.cuda.get_device_name(0),
        "arch": arch,
        "vram_gb": round(props.total_memory / 1e9, 2),
        "bandwidth": [],
        "gemm": [],
        "stride": [],
    }
    banner(1, 4, "ENVIRONMENT")
    say("torch        : %s" % results["torch"])
    say("torch HIP    : %s  (torch's bundled HIP version only --" % results["hip"])
    say("                NOT the installed ROCm stack version)")
    say("device       : %s" % results["device"])
    say("arch         : %s" % arch)
    say("VRAM         : %.2f GB" % results["vram_gb"])

    def timeit(fn, reps):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(reps):
            fn()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / 1000.0 / reps

    # ---------------- Phase 2: bandwidth vs working-set size ----------------
    banner(2, 4, "BANDWIDTH SWEEP -- copy speed vs buffer size")
    say("Watching for the ledges: L2 is ~8 MB, Infinity Cache is ~64 MB")
    say("on this card. Where GB/s falls off a cliff is the cache boundary.")
    # Peak live VRAM is the 1024 MB step: two fp32 buffers = ~2.05 GB of
    # the 16 GB card. Do not raise the top size without re-checking that.
    sizes_mb = [1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024]
    for i, mb in enumerate(sizes_mb):
        n = int(mb * 1e6 // 4)
        a = torch.randn(n, device=dev, dtype=torch.float32)
        b = torch.empty(n, device=dev, dtype=torch.float32)
        reps = max(5, min(60, int(3e8 / (n * 4))))
        t = timeit(lambda: b.copy_(a), reps)
        gbs = (2.0 * n * 4) / t / 1e9
        results["bandwidth"].append({"mb": mb, "gb_s": round(gbs, 1)})
        say("  [%2d/%d] %5d MB : %8.1f GB/s" % (i + 1, len(sizes_mb), mb, gbs))
        del a, b
    torch.cuda.empty_cache()
    bw = results["bandwidth"]
    cliffs = []
    for j in range(1, len(bw)):
        if bw[j - 1]["gb_s"] > 0 and bw[j]["gb_s"] < 0.78 * bw[j - 1]["gb_s"]:
            cliffs.append("%d MB -> %d MB (%.0f -> %.0f GB/s)"
                          % (bw[j - 1]["mb"], bw[j]["mb"], bw[j - 1]["gb_s"], bw[j]["gb_s"]))
    results["bw_cliffs_flagged"] = cliffs
    if cliffs:
        say("FLAGGED CLIFFS (drop > 22% between neighbours):")
        for c in cliffs:
            say("  * " + c)
    else:
        say("No sharp cliff flagged by the >22% rule -- read the table raw.")

    # ---------------- Phase 3: GEMM working-set sweep ----------------
    banner(3, 4, "GEMM SWEEP -- FP16 square matmul vs size")
    say("Footprint = 3 matrices x N x N x 2 bytes (decimal MB, as in")
    say("the table). Crosses ~8 MB near N=1155 and ~64 MB near N=3266.")
    say("Watching TFLOPS for steps there.")
    ns = [512, 768, 1024, 1280, 1536, 2048, 2560, 3072, 3584, 4096, 5120, 6144, 8192]
    for i, n in enumerate(ns):
        a = torch.randn(n, n, device=dev, dtype=torch.float16)
        b = torch.randn(n, n, device=dev, dtype=torch.float16)
        c = torch.empty(n, n, device=dev, dtype=torch.float16)
        reps = max(3, min(30, int(2e10 / (n ** 3)) + 3))
        t = timeit(lambda: torch.mm(a, b, out=c), reps)
        tflops = 2.0 * n ** 3 / t / 1e12
        foot_mb = 3 * n * n * 2 / 1e6
        results["gemm"].append({"n": n, "footprint_mb": round(foot_mb, 1), "tflops": round(tflops, 2)})
        say("  [%2d/%d] N=%5d  footprint %7.1f MB : %6.2f TFLOPS" % (i + 1, len(ns), n, foot_mb, tflops))
        del a, b, c
    torch.cuda.empty_cache()

    # ---------------- Phase 4: stride spot-check ----------------
    banner(4, 4, "STRIDE SPOT-CHECK -- strided read on a 256 MB buffer")
    say("A spot check only (panel cluster F lite): if some strides fall")
    say("off a ledge, that is a follow-up, not a verdict.")
    n = int(256e6 // 4)
    buf = torch.randn(n, device=dev, dtype=torch.float32)
    strides = [1, 2, 4, 8, 16, 32, 64]
    for i, k in enumerate(strides):
        view = buf[::k]
        reps = max(3, min(40, int(6e7 / max(1, view.numel()))))
        t = timeit(lambda: view.sum(), reps)
        touched = view.numel() * 4
        gbs = touched / t / 1e9
        results["stride"].append({"stride": k, "gb_s_touched": round(gbs, 1)})
        say("  [%d/%d] stride %3d : %8.1f GB/s of touched bytes" % (i + 1, len(strides), k, gbs))
    del buf

    # ---------------- Summary ----------------
    say("")
    say("=" * 68)
    say("== SUMMARY (the big lines)")
    say("== device: %s (%s), torch %s, HIP %s" % (results["device"], arch, results["torch"], results["hip"]))
    peak = max(results["bandwidth"], key=lambda r: r["gb_s"])
    last = results["bandwidth"][-1]
    say("== peak copy bandwidth: %.0f GB/s at %d MB" % (peak["gb_s"], peak["mb"]))
    say("== copy bandwidth at 1024 MB: %.0f GB/s" % last["gb_s"])
    if cliffs:
        say("== bandwidth cliffs flagged at: " + "; ".join(cliffs))
    else:
        say("== no sharp bandwidth cliff flagged")
    g = results["gemm"]
    say("== GEMM: %.2f TFLOPS at N=1024 -> %.2f TFLOPS at N=8192" % (g[2]["tflops"], g[-1]["tflops"]))
    say("== full tables are in cache_cliff_results.txt / .json beside the script")
    say("=" * 68)
    results["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(TXT, "w") as f:
        f.write("\n".join(_lines) + "\n")
    with open(JSN, "w") as f:
        json.dump(results, f, indent=1)
    say("Results written to: " + TXT)
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except Exception:
        traceback.print_exc()
        try:
            _lines.append("FAIL: unhandled exception")
            _lines.append(traceback.format_exc())
            flush_txt()
            flush_json({"status": "exception",
                        "note": "unhandled exception; see cache_cliff_results.txt"})
        except Exception:
            pass
        code = 1
    sys.exit(code)
