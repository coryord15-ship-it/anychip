import json, datetime, subprocess, hashlib
p="~/joe-link/opt-shmemlat-phases.json"
d=json.load(open(p))
d["headline"]="SHMEM LATENCY \u2014 DONE. Best SHMEM path (host-API put) at MoE sizes: 6.1 us @4 KB, 13.2 us @16 KB, 51.5 us @64 KB, 204 us @256 KB (~1.27 GB/s ceiling) vs hipMemcpy P2P 16.2/16.7/20.4/35.3 us and host-staged 98.5/102.8/44.0/124.7 us. Device-API put/get verify clean but crawl at 0.033/0.021 GB/s (single-thread AND cooperative). Host-API get FAILS verification at >=1 KB. Crossover vs host-staged between 16 KB and 64 KB. VERDICT: a SHMEM-path split-inference retest is NOT worth building \u2014 SHMEM adds overhead vs the incumbent hipMemcpy path, it does not remove it. Record: record-rocshmem-latency.md."
d["items"][1]["state"]="done"
d["items"][1]["note"]="DONE \u2014 all 10 sizes, interleaved, verified per size/path. Host put 0\u21921: 3.1 us @64 B \u2192 13,186 us @16 MB (flat ~1.27 GB/s). Device put/get: correct everywhere, 0.033/0.021 GB/s flat \u2014 cooperative 256-thread variant identical (run 2). Host get: INVALID at >=1 KB (host-filled source) and still exactly 4 bad int32 at >=16 KB with a device-filled source \u2014 not timed, not trustworthy."
d["items"][2]["state"]="done"
d["items"][2]["note"]="DONE \u2014 same session, interleaved. hipMemcpy P2P: ~16 us floor, 11\u201313 GB/s at >=1 MB. Host-staged (pinned host buffer): ~98 us floor at small sizes, ~8 GB/s at 4\u201316 MB. Crossover: SHMEM host put beats host-staged only below ~16\u201364 KB; staged and memcpy win above."
d["items"][3]["state"]="done"
d["items"][3]["note"]="DONE \u2014 record-rocshmem-latency.md: full size x path table, clock snapshot (low idle clock levels noted; ratios protected by same-session interleaving), MoE-range numbers, crossover, and the bottom-line verdict: SHMEM-path split-inference retest NOT worth building."
d["updated"]=datetime.datetime.now().isoformat(timespec="seconds")
open(p,"w").write(json.dumps(d)+"\n")
print("FLIPPED", d["updated"])
def run(c):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=120); return (r.stdout+r.stderr).strip()
print(run("md5sum /opt/rocm/lib/librocshmem* 2>&1; ls ~/joe-link/opt-sparselt-phases.json && md5sum ~/joe-link/opt-sparselt-phases.json"))
print("[done] close")
import time; print("HOLD",flush=True); time.sleep(20)
