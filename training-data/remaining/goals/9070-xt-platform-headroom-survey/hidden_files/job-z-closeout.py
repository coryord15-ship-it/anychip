#!/usr/bin/env python3
"""Survey closeout: flip the survey tab — C+D done, E done, A's note updated
with the widened-scope label (Cory's Dec 14 restatement + sequencing: the
gfx1201 full-treatment library build is QUEUED, not started; Cory decides
when the survey closes)."""
import json, os, time
os.nice(10)
HOME = "~"
def out(s=""): print(s, flush=True)
pj = f"{HOME}/joe-link/survey-phases.json"
ph = json.load(open(pj))
ph["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
for it in ph["items"]:
    n = it["name"]
    if n.startswith("A "):
        it["note"] = ("PROBE VERDICT (as filed): no demonstrated headroom vs ggml Q8_0 for decode (tg 115.2 t/s at 3B; formats byte-identical); "
                      "packed GEMV beats the FP16 carrier 2.0-2.8x streaming. SCOPE WIDENED by Cory's Dec 14 restatement: the 9070 gets the full own-library "
                      "treatment (gfx1201 kernel library + per-shape winner catalog) — QUEUED AFTER this survey per his sequencing; the build does NOT auto-start, Cory decides at survey close. "
                      "Grading for it: 5700 XT + CPU FP64 anchor hold the answer key.")
    if n.startswith("C"):
        it["state"] = "done"
        it["note"] = ("VERDICT: the stock spill config is already optimal. ncmoe 20 best (49.1 t/s warm; 30/40 hurt ~-31%; 10 doesn't fit); mmap is the best load mode "
                      "(none/dio/mlock all hurt 6-11%); threads saturate at ~8 (4 hurts -14%); NUMA + poll = noise. Marshaling-yard validated as a transfer pattern in torch "
                      "(16MB pinned-staged bursts: 28.0 GB/s = 3.5x naive fetches, full link speed) but llama.cpp has no staging API to attach it to and its path shows no naive-pattern deficit. Nothing to install.")
    if n.startswith("E "):
        it["state"] = "done"
        it["note"] = ("VERDICT: no role survives measurement. The iGPU's zero-copy read of host RAM is 17.4 GB/s - SLOWER than the 9070 reading the same RAM over PCIe (28.9). "
                      "Gather: CPU 15.4us beats iGPU 43.6us. Repack: CPU 3.9 and 9070 17.5 GB/s beat iGPU 0.9. FP64 grading: correct but 18.9 GFLOPS (~30x below the 9070). "
                      "Dec 11 closure stands, now with the bounded roles measured and closed too. Nothing installed.")
json.dump(ph, open(pj, "w"), indent=1)
out("phases flipped: C+D=done, E=done, A note updated")
out("CLOSEOUT DONE")
