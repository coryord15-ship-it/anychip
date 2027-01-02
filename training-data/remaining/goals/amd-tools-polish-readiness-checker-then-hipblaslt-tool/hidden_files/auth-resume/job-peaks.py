import json, os

os.nice(10)
RES = "/mnt/nvme-stage/auth-work/results"
for block in ("blk-9070-big",):
    for cand in ("baseline", "f16_e4m11", "blk_int8el_b16_fp16", "B8-X2",
                 "B8-X1", "blk_f8_e4m3_b32_fp16", "blk_int4el_b16_fp16",
                 "B4-X1", "F4-X1"):
        r = json.load(open(f"{RES}/{block}__{cand}.json"))
        print(f"{block} {cand}: after_load={r['vram_after_load_bytes']} "
              f"peak={r['vram_peak_bytes']} total={r['device_total_bytes']}")
print("=== done ===")
