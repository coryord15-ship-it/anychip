# ==== Fetch the HEAD (load/accounting section) of card 14's server logs.
import os

JOB_DIR = (r"D:\Dropbox\Dropbox\joe-link\jobs"
           r"\20261226-101832-anychip-resident-split-qwen4")
for name in ("resident-S_single_9070-server.log",
             "resident-R_split_9070_5700-server.log",
             "resident-R0_split_no_cpu_moe-server.log"):
    p = os.path.join(JOB_DIR, name)
    print(f"===== {name} HEAD =====", flush=True)
    with open(p, "r", encoding="utf-8", errors="replace") as fh:
        lines = fh.read().splitlines()
    # print load-section lines: everything up to 'model loaded', trimmed
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if "unused tensor" in s:
            continue
        print(s[:250], flush=True)
        if "model loaded" in s:
            break
print("=== FETCH-LOG-HEADS DONE (status=done) ===", flush=True)
