import json, os
for name in ("s1_verify_ab.json", "s1_verify_rig.json", "s1_census_torch.json"):
    p = os.path.expanduser(f"~/battery-out/{name}")
    try:
        d = json.load(open(p))
        keep = {k: d[k] for k in ("sclk_mhz_min", "sclk_mhz_max", "sclk_mhz_median",
                                  "clock_log_n", "pin") if k in d}
        if "sclk_samples_mhz" in d:
            s = d["sclk_samples_mhz"]
            keep["sclk_samples"] = s
        print(name, json.dumps(keep), flush=True)
    except Exception as e:
        print(name, "ERR", e, flush=True)
print("FETCH DONE", flush=True)
