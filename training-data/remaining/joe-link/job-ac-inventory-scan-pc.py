import os, re, csv, shutil, time, sys

HOME = os.path.expanduser("~")
OUT = os.path.join(HOME, "anychip-inventory")
FILES_DIR = os.path.join(OUT, "files")
os.makedirs(FILES_DIR, exist_ok=True)

SCRIPT_EXT = {".py", ".sh", ".cpp", ".hip", ".c", ".comp", ".glsl", ".ps1", ".bat"}
RESULT_EXT = {".json", ".jsonl", ".csv", ".md", ".log", ".txt"}
KEYWORDS = ["tflops", "tops", "tok/s", "gemm", "fp8", "bf16", "int8", "wmma",
            "hipblaslt", "rocblas", "vulkan", "bench", "wave", "stage", "census", "probe"]
KW = re.compile("|".join(re.escape(k) for k in KEYWORDS), re.I)
SKIP_DIRS = {".cache", "node_modules", ".git", "site-packages", "__pycache__", ".git"}
COPY_CAP = 5_000_000

def skip_dir(name):
    low = name.lower()
    return name in SKIP_DIRS or "venv" in low or low == ".venv"

rows = []
n_dirs = 0
t0 = time.time()
for root, dirs, files in os.walk(HOME):
    dirs[:] = [d for d in dirs if not skip_dir(d)]
    # do not descend into our own output
    if os.path.abspath(root).startswith(os.path.abspath(OUT)):
        dirs[:] = []
        continue
    n_dirs += 1
    if n_dirs % 200 == 0:
        print(f"...scanned {n_dirs} dirs, {len(rows)} hits, {time.time()-t0:.0f}s", flush=True)
    for fn in files:
        path = os.path.join(root, fn)
        rel = os.path.relpath(path, HOME)
        ext = os.path.splitext(fn)[1].lower()
        try:
            st = os.stat(path)
        except OSError:
            continue
        kind = None
        hit = ""
        if ext in SCRIPT_EXT:
            kind = "script"
            m = KW.search(fn)
            hit = m.group(0).lower() if m else ""
        elif ext in RESULT_EXT:
            m = KW.search(fn)
            if m:
                kind = "result"
                hit = m.group(0).lower()
            elif st.st_size <= 2_000_000:
                try:
                    with open(path, "rb") as f:
                        head = f.read(200_000)
                    m = KW.search(head.decode("utf-8", "ignore"))
                    if m:
                        kind = "result"
                        hit = m.group(0).lower()
                except OSError:
                    pass
        if not kind:
            continue
        copied = ""
        if st.st_size <= COPY_CAP:
            dest = os.path.join(FILES_DIR, rel)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            try:
                shutil.copy2(path, dest)
                copied = "yes"
            except OSError as e:
                copied = f"FAIL:{e}"
        else:
            copied = "too-big"
        rows.append({
            "relpath": rel.replace(os.sep, "/"),
            "size": st.st_size,
            "mtime": time.strftime("%Y-%m-%d", time.localtime(st.st_mtime)),
            "kind": kind,
            "keyword": hit,
            "copied": copied,
        })

man = os.path.join(OUT, "pc-manifest.csv")
with open(man, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["relpath", "size", "mtime", "kind", "keyword", "copied"])
    w.writeheader()
    w.writerows(rows)

scripts = sum(1 for r in rows if r["kind"] == "script")
results = sum(1 for r in rows if r["kind"] == "result")
copied = sum(1 for r in rows if r["copied"] == "yes")
toobig = sum(1 for r in rows if r["copied"] == "too-big")
print(f"SCAN DONE in {time.time()-t0:.0f}s: {len(rows)} files ({scripts} scripts, {results} results), copied {copied}, too-big {toobig}", flush=True)
import collections
top = collections.Counter(r["relpath"].split("/")[0] for r in rows)
for name, n in top.most_common(30):
    print(f"TOPDIR {name}: {n}", flush=True)
print("manifest:", man, flush=True)
print("done", flush=True)
