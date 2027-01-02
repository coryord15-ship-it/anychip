import os
JOB_DIR = r"D:\Dropbox\Dropbox\joe-link\jobs\20261226-122055-anychip-pstate-hold"
print("FILES", os.listdir(JOB_DIR), flush=True)
for name in os.listdir(JOB_DIR):
    if name.endswith((".log", ".txt", ".out")):
        p = os.path.join(JOB_DIR, name)
        with open(p, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("RESULT"):
                    print(line, end="", flush=True)
print("=== FETCH-PSTATE-HOLD DONE (status=done) ===", flush=True)
