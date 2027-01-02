import json, datetime
p="~/joe-link/opt-shmemlat-phases.json"
d=json.load(open(p))
d["items"][0]["state"]="done"
d["items"][0]["note"]="DONE \u2014 tab live (SHMEM LATENCY on /watch, SPARSELT DIAG gone, /opt/shmemlat serving); bench harness built from the Series 2 Config A harnesses (latbench.cc on the box, ~/rocshmem-lat/)."
d["items"][1]["state"]="running"
d["items"][1]["note"]="Bench run 1 DONE (all 10 sizes, interleaved, movement verified per size/path): host-API put is the fastest SHMEM path (~1.1\u20131.3 GB/s large, 3\u20136 us at KB sizes); single-thread device-API put/get crawl at 0.02\u20130.03 GB/s; host-API GET FAILS verification at >=1 KB (valid only at 64/256 B) \u2014 under investigation (device-filled-source recheck + cooperative-thread device API variant running next)."
d["items"][2]["state"]="running"
d["items"][2]["note"]="Baselines measured in the same interleaved session: hipMemcpy P2P ~7\u201313 GB/s large, ~16\u201324 us floor at small sizes; host-staged (pinned) ~2\u20138 GB/s large but a ~98 us floor at small sizes."
d["updated"]=datetime.datetime.now().isoformat(timespec="seconds")
open(p,"w").write(json.dumps(d)+"\n")
print("FLIPPED", d["updated"])
import time; print("HOLD",flush=True); time.sleep(20)
