import os

def show(path):
    print(f"===== {path} =====")
    try:
        with open(path, "r", errors="replace") as f:
            print(f.read())
    except Exception as e:
        print("ERR", e)

show(r"D:\tools\bisect30039\configure.bat")
show(r"D:\tools\bisect30039\build-fc82583.bat")

SDK = r"D:\strata-test-20261220\.rocm-win\Lib\site-packages\_rocm_sdk_devel"
for sub in ("bin", "llvm\\bin", "lib\\cmake"):
    p = os.path.join(SDK, sub)
    print(f"=== {p} ===")
    if os.path.isdir(p):
        names = sorted(os.listdir(p))
        print(f"({len(names)} entries)")
        print("\n".join(names[:60]))
    else:
        print("MISSING")

LIB = r"D:\strata-test-20261220\.rocm-win\Lib\site-packages\_rocm_sdk_libraries"
p = os.path.join(LIB, "lib", "cmake")
print(f"=== {p} ===")
if os.path.isdir(p):
    print("\n".join(sorted(os.listdir(p))[:60]))
else:
    print("MISSING")
print("RECON3 DONE")
