CONFIG = __CFG__  # fill_submit placeholder (unused)
import os, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
G = r"D:\models\llm\meta-models\Muse-Glimmer-1.5-30B-GGUF"
tot = 0
if os.path.isdir(G):
    for n in sorted(os.listdir(G)):
        p = os.path.join(G, n)
        if os.path.isfile(p):
            s = os.path.getsize(p); tot += s
            print(f"FILE {n} {s} ({s/1e9:.2f} GB)", flush=True)
    print(f"TOTAL {tot} ({tot/1e9:.2f} GB)", flush=True)
else:
    print("DIR MISSING", flush=True)
print("=== GLIMMER GGUF SIZE DONE (status=done) ===", flush=True)
