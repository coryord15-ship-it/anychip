#!/usr/bin/env python3
"""Derive batchB_main.py from batchA_main.py: same legs, looped over the
5700 XT and the iGPU, results combined per device."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "batchA_main.py"), encoding="utf-8").read()

old_results = '''RESULTS = {"job": "anychip-vulkan-batchA-9070", "device": {}, "subsets": [],
           "real_tensor": None, "throughput": [], "errors": []}'''
new_results = '''def fresh_results():
    return {"job": "anychip-vulkan-batchB-5700-igpu", "device": {},
            "subsets": [], "real_tensor": None, "throughput": [],
            "errors": []}


RESULTS = fresh_results()'''
assert old_results in src
src = src.replace(old_results, new_results)

old_total = "TOTAL_STEPS = [15 + 6 + (0 if NO_MODEL else 5)]"
assert old_total in src
src = src.replace(old_total,
                  "TOTAL_STEPS = [2 * (15 + 6 + (0 if NO_MODEL else 5))]")

idx = src.index("def main():")
src = src[:idx] + '''def run_one_device(match):
    global RESULTS, DEV_MATCH
    DEV_MATCH = match
    RESULTS = fresh_results()
    probe_spv = base64.b64decode(PROBE_SPV_B64)
    gemv_spv = base64.b64decode(GEMV_SPV_B64)
    gpu = Gpu(probe_spv, gemv_spv)
    cx = gpu.cx
    for idx, name, dtype in cx.devices:
        print(f"DEVICE {idx}: {name} (type {dtype})", flush=True)
    print(f"SELECTED index={cx.device_index} name={cx.device_name}",
          flush=True)
    RESULTS["device"] = {"index": cx.device_index, "name": cx.device_name,
                         "all": [n for _i, n, _t in cx.devices]}
    subsets_leg(gpu)
    if not NO_MODEL:
        real_tensor_leg(gpu)
    throughput_leg(gpu)
    return RESULTS


def main():
    print("ANYCHIP VULKAN BATCH B - packed-format probes on 5700 XT + iGPU",
          flush=True)
    combined = {"job": "anychip-vulkan-batchB-5700-igpu", "devices": {}}
    for match in ("5700", "Graphics"):
        try:
            res = run_one_device(match)
            combined["devices"][res["device"].get("name", match)] = res
        except Exception as exc:
            combined["devices"][match] = {
                "error": f"{type(exc).__name__}: {exc}"}
            print(f"DEVICE {match} FAILED: {type(exc).__name__}: {exc}",
                  flush=True)
    blob = json.dumps(combined, separators=(",", ":")).encode()
    print("RESULTS_JSON_B64_BEGIN", flush=True)
    b64 = base64.b64encode(blob).decode()
    for i in range(0, len(b64), 1000):
        print(b64[i:i + 1000], flush=True)
    print("RESULTS_JSON_B64_END", flush=True)
    print("=== ANYCHIP-VULKAN-BATCHB-5700-IGPU DONE (status=done) ===",
          flush=True)


main()
'''
out = os.path.join(HERE, "batchB_main.py")
with open(out, "w", encoding="utf-8") as fh:
    fh.write(src)
print("wrote", out, len(src), "chars")
