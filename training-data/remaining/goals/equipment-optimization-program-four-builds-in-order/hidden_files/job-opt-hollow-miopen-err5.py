#!/usr/bin/env python3
lines=open("~/hollow-libs/miopen-build.log").read().splitlines()
chunk=lines[1678:2262]
for i,l in enumerate(chunk):
    if "***" in l or "Error" in l or "error" in l.lower():
        print(1679+i, l[:250])
print("---context before final---")
for l in chunk[-30:]:
    print(l[:200])
print("[done] err5")
