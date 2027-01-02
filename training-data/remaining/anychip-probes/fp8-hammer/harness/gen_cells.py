#!/usr/bin/env python3
"""Generate FP8 Hammer cell files per MANIFEST.md. Run on the VM."""
import os
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cells")
os.makedirs(OUT, exist_ok=True)
FMTS = ["e4m3", "e5m2"]
LAYS = ["NN", "NT", "TN", "TT"]

def w(name, lines):
    with open(os.path.join(OUT, name), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(name, len(lines))

# ---------------- F1 pick hunting: 60 shapes x 4 lay x 2 fmt = 480 ----------------
F1_SHAPES = [
 (64,64,64),(128,128,128),(256,256,256),(512,512,512),(1024,1024,1024),(2048,2048,2048),
 (128,128,4096),(128,128,16384),(256,256,8192),(512,512,4096),(512,512,16384),(256,256,16384),
 (4,4,65536),(16,2,1048576),(4,4,262144),(8,8,131072),(16,16,65536),(32,4,1048576),(2,2,262144),(64,64,65536),
 (1,4096,6656),(1,6656,4096),(1,19968,6656),(1,256,6656),(1,2048,2048),(1,1024,4096),
 (512,4096,6656),(4096,4096,4096),(2048,2048,4096),(1024,4096,2048),(4096,11008,4096),(8192,2048,2048),
 (4096,64,4096),(64,4096,4096),(8192,32,8192),(32,8192,8192),(1024,128,16384),(128,1024,16384),
 (100,100,100),(96,80,1000),(384,384,1000),(1000,1000,1000),(136,72,4104),(520,264,2056),
 (16384,128,512),(32768,64,256),(8192,256,1024),(2048,512,512),
 (640,640,640),(768,768,2048),(1536,1536,1536),(896,1152,3072),(1152,896,1024),(3072,768,768),
 (256,256,32768),(256,256,131072),(512,128,524288),(128,512,524288),
 (192,192,192),(2048,512,8192),
]
assert len(F1_SHAPES) == 60, len(F1_SHAPES)
w("f1.txt", [f"pick {fm} {lay} {M} {N} {K}" for (M,N,K) in F1_SHAPES for lay in LAYS for fm in FMTS])

# ---------------- F2 census: 40 shapes x 4 x 2 = 320 ----------------
F2_EXTRA = []
for K in (1,2,4,8,24,40,100,1000,4104):
    F2_EXTRA.append((128,128,K))
for d in (1,3,7,15):
    F2_EXTRA.append((d,128,4096)); F2_EXTRA.append((128,d,4096))
F2_EXTRA += [(33,33,33),(1023,1023,1023),(2049,2049,2049),(4097,127,8192),(127,4097,8192)]
F2_SHAPES = F1_SHAPES[:18] + F2_EXTRA
assert len(F2_SHAPES) == 40, len(F2_SHAPES)
w("f2.txt", [f"census {fm} {lay} {M} {N} {K}" for (M,N,K) in F2_SHAPES for lay in LAYS for fm in FMTS])

# ---------------- F3 coarse: 13 K x 3 geo x (2 fp8 + bf16) ----------------
F3_KS = [256,512,1024,2048,4096,8192,16384,32768,65536,131072,262144,524288,1048576]
F3_GEO = [(128,128),(512,512),(1024,256)]
w("f3_coarse.txt", [f"pick {fm} NT {M} {N} {K}" for K in F3_KS for (M,N) in F3_GEO for fm in FMTS+["bf16"]])

# ---------------- F5 real-model shapes ----------------
GLIMMER = [("q",4096,6656),("k",256,6656),("v",256,6656),("o",6656,4096),
           ("gate",19968,6656),("up",19968,6656),("down",6656,19968),("lm_head",202048,6656)]
QWEN4 = [("q",4096,2048),("kv",512,2048),("o",2048,4096),
         ("exp_gateup",1024,2048),("exp_down",2048,512),("lm_head",248320,2048)]
f5 = []
for name,N,K in GLIMMER:
    for M in (1,512,4096,16384):
        for lay in ("NT","TN"):
            for fm in FMTS: f5.append(f"pick {fm} {lay} {M} {N} {K}")
for name,N,K in QWEN4:
    for M in (1,512,4096):
        for lay in ("NT","TN"):
            for fm in FMTS: f5.append(f"pick {fm} {lay} {M} {N} {K}")
w("f5.txt", f5)  # 128 + 72 = 200

# ---------------- F7 hostile inputs: 4 fills x 3 K x 2 shapes x 2 lay x 2 fmt = 96 ----------------
f7 = []
for fill in ("rand","wide","denorm","floor"):
    for K in (4096,65536,262144):
        for (M,N) in ((128,128),(256,256)):
            for lay in ("NT","NN"):
                for fm in FMTS: f7.append(f"pick {fm} {lay} {M} {N} {K} --fill {fill}")
w("f7.txt", f7)

# ---------------- F8 primes: 12 x 4 x 2 = 96 ----------------
PRIMES = [(1027,1031,1033),(509,521,4099),(1021,1021,1021),(271,277,8191),(409,409,16381),
          (61,59,65521),(2011,2011,2011),(127,127,32749),(8191,127,127),(127,8191,127),
          (997,991,991),(3,5,104729)]
w("f8_primes.txt", [f"pick {fm} {lay} {M} {N} {K}" for (M,N,K) in PRIMES for lay in LAYS for fm in FMTS])

# ---------------- F8 ldpad: 8 shapes x 2 sides x 4 lay x 2 fmt = 128 ----------------
LD_BASE = [(512,512,4096),(128,128,16384),(1024,1024,1024),(256,256,8192),
           (64,64,65536),(2048,2048,4096),(100,100,100),(4096,64,4096)]
f8ld = []
for (M,N,K) in LD_BASE:
    for side,(pa,pb) in (("lda",(1,0)),("ldb",(0,1))):
        for lay in LAYS:
            for fm in FMTS: f8ld.append(f"ldpad {fm} {lay} {M} {N} {K} --padA {pa} --padB {pb}")
w("f8_ldpad.txt", f8ld)

# ---------------- F8 batch: 28 ----------------
f8b = []
for B in (1,100,1000,16384,65536,139776,200000):
    for fm in FMTS: f8b.append(f"batch {fm} NT 16 1 3 {B} full")
for B in (1,100,1000):
    for fm in FMTS: f8b.append(f"batch {fm} NT 128 128 4096 {B} full")
for B in (16384,65536,139776,200000):
    for fm in FMTS: f8b.append(f"batch {fm} NT 128 128 4096 {B} bcast --dout bf16")
w("f8_batch.txt", f8b)

# ---------------- F8 wsflip: 16 shapes x 2 lay x 2 fmt = 64 ----------------
WS_SHAPES = [(512,512,4096),(16,2,1048576),(128,128,16384),(2048,2048,4096),(4,4,65536),
             (1024,1024,1024),(256,256,32768),(100,100,100),(4096,64,4096),(1,4096,6656),
             (768,768,2048),(32,4,1048576),(16384,128,512),(96,80,1000),(512,512,16384),(64,4096,4096)]
w("f8_wsflip.txt", [f"wsflip {fm} {lay} {M} {N} {K}" for (M,N,K) in WS_SHAPES for lay in ("NN","NT") for fm in FMTS])

# ---------------- F8 cold/warm: 16 shapes x 2 fmt = 32 (driver runs pickidx twice) ----------------
w("f8_coldwarm.txt", [f"{fm} NT {M} {N} {K}" for (M,N,K) in WS_SHAPES for fm in FMTS])

# ---------------- F8 degen cases (driver: process per case) ----------------
w("f8_degen.txt", [f"{fm} {lay} {cs}" for cs in ("m0","n0","k0","one","k1","mn1","aliasA","aliasB")
                   for lay in ("NN","NT") for fm in FMTS])

# ---------------- F9 splitk: 8 shapes x 7 configs x 2 fmt = 112 ----------------
F9_SHAPES = [(512,512,4096),(128,128,16384),(256,256,65536),(1024,1024,8192),
             (2048,2048,4096),(64,64,262144),(4096,4096,4096),(128,512,131072)]
f9 = []
for (M,N,K) in F9_SHAPES:
    for fm in FMTS:
        f9.append(f"splitk {fm} {M} {N} {K} 1 fp32")
        for ch in (2,8,32):
            for acc in ("fp32","fp16"):
                f9.append(f"splitk {fm} {M} {N} {K} {ch} {acc}")
w("f9.txt", f9)
print("done")
