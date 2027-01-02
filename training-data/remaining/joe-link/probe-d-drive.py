import os, json
out = {"drive_D_root": [], "linux_named": []}
try:
    for name in sorted(os.listdir("D:\\")):
        out["drive_D_root"].append(name)
        low = name.lower()
        if any(k in low for k in ("linux", "ubuntu", "boot", "iso", "joe-link")):
            out["linux_named"].append(name)
except Exception as e:
    out["error"] = repr(e)
for probe in [r"D:\joe-link", r"D:\linux-boot-kit", r"D:\ubuntu"]:
    out[probe] = os.path.exists(probe)
print(json.dumps(out, indent=1))
