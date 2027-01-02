# ==== Fetch the full (small) server logs for card 14's joint accounting.
import os

JOB_DIR = (r"D:\Dropbox\Dropbox\joe-link\jobs"
           r"\20261226-101832-anychip-resident-split-qwen4")
for name in ("resident-S_single_9070-server.log",
             "resident-R_split_9070_5700-server.log",
             "resident-R0_split_no_cpu_moe-server.log"):
    p = os.path.join(JOB_DIR, name)
    print(f"===== {name} =====", flush=True)
    with open(p, "r", encoding="utf-8", errors="replace") as fh:
        print(fh.read(), flush=True)
print("=== FETCH-FULL-LOGS DONE (status=done) ===", flush=True)
