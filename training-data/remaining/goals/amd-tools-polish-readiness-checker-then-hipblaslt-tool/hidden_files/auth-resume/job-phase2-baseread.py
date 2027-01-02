#!/usr/bin/env python3
import glob, json, os
os.nice(10)
for path in sorted(glob.glob("/mnt/nvme-stage/auth-work/phase2/results/"
                             "*__baseline.json") +
                   glob.glob("/mnt/nvme-stage/auth-work/phase2/results/"
                             "*__reference-q4km.json")):
    d = json.load(open(path))
    print(f"== {os.path.basename(path)}")
    print(f"   ppl={d.get('ppl')} slices={d.get('slice_ppls')}")
    b = d.get("bench") or {}
    print(f"   bench pp={b.get('pp512')} tg={b.get('tg128')} "
          f"vram={d.get('vram_peaks')}")
    for i, g in enumerate(d.get("generations") or [], 1):
        print(f"   gen{i}: {str(g)[:90]!r}")
print("=== done ===")
