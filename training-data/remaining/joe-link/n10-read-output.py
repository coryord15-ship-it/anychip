# n10-read-output.py -- print the SUMMARY block of the N10 job output.
import glob
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

base = r"D:\Dropbox\Dropbox\joe-link\jobs\20261129-130942-n10-kv-depth"
print("dir exists:", os.path.isdir(base), flush=True)
if os.path.isdir(base):
    for f in sorted(os.listdir(base)):
        print(" file:", f, os.path.getsize(os.path.join(base, f)),
              flush=True)
    for cand in ("output.txt", "output.log", "stdout.txt"):
        p = os.path.join(base, cand)
        if os.path.isfile(p):
            txt = open(p, encoding="utf-8", errors="replace").read()
            i = txt.find("===SUMMARY===")
            j = txt.find("===END SUMMARY===")
            print("-----SUMMARY BLOCK-----", flush=True)
            print(txt[i:j + 16] if i >= 0 else txt[-4000:], flush=True)
            print("-----END-----", flush=True)
            break
print("N10 READ DONE", flush=True)
