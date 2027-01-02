import os, shutil, stat, json

CONFIG = __CFG__  # fill_submit placeholder (unused)

# Cory approved deleting exactly these, Dec 29, 2026 ("Delete everything on the list").
TARGETS = [
    r"D:\auth-work",
    r"D:\sp-ai",
    r"C:\sp-ai",
    r"D:\YourProject",
    r"D:\videogen",
    r"D:\strata-test-20261220",
    r"D:\tools\pr17735-run",
    r"C:\pinokio",
    r"D:\models\work\loyal-6gb",
]
KEEPERS = [r"D:\models\work\auth-phase2", r"D:\models\llm", r"D:\our-exl3", r"D:\Joe"]

def free_gb(drive):
    t, u, f = shutil.disk_usage(drive)
    return round(f / 1e9, 1)

def on_rm_error(func, path, exc_info):
    try:
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
        func(path)
    except Exception as e:
        print(f"STUCK {path}: {e}", flush=True)

print(f"BEFORE C: free_gb={free_gb('C:\\')} D: free_gb={free_gb('D:\\')}", flush=True)
for t in TARGETS:
    assert t in TARGETS and t not in KEEPERS
    if not os.path.exists(t):
        print(f"ABSENT {t}", flush=True)
        continue
    try:
        shutil.rmtree(t, onerror=on_rm_error)
    except Exception as e:
        print(f"ERROR {t}: {e}", flush=True)
    print(f"AFTER_DELETE {t} exists={os.path.exists(t)}", flush=True)
for k in KEEPERS:
    print(f"KEEPER {k} exists={os.path.exists(k)}", flush=True)
print(f"AFTER C: free_gb={free_gb('C:\\')} D: free_gb={free_gb('D:\\')}", flush=True)
print("=== CLEANUP DELETE DONE ===", flush=True)
