import os

roots = [
    r"D:\strata-test-20261220\.rocm-win\Lib\site-packages\_rocm_sdk_devel",
    r"D:\strata-test-20261220\.rocm-win\Lib\site-packages\_rocm_sdk_core",
]
for root in roots:
    print("ROOT", root)
    hits = 0
    for dirpath, dirnames, filenames in os.walk(root):
        if "bitcode" in os.path.basename(dirpath).lower():
            print("BITCODE DIR", dirpath, "files:", filenames[:5])
            hits += 1
        for fn in filenames:
            if fn.startswith("ockl") or fn == "ocml.bc":
                print("BC", os.path.join(dirpath, fn))
                hits += 1
        if hits > 12:
            break
print("PROBE DONE")
